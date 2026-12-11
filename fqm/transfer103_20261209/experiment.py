"""Test conservative fusion of three successive models against the incumbent."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blend = load("prior_fusion", HERE.parent / "transfer83_20261208" / "experiment.py")
core, shared = blend.core, blend.shared
PROFILES = ("native", "gap1", "gap2", "gap3", "codec_bridge")
ANCHOR = blend.ANCHOR
SOURCES = {
    "spatial_bag_curriculum": "transfer100_20261209",
    "long_ema": "transfer101_20261209",
    "wavelet_statistical_dependence": "transfer102_20261209",
}


def members():
    records = {}
    for name, source in SOURCES.items():
        root = HERE.parent / source
        protocol = root / "protocol"
        if name == "long_ema":
            folder = protocol / "train" / name
            weights = folder / "average.pt"
            scorer = "quadrant_mean"
        else:
            folder = protocol / name
            locked = shared.read(folder / "lock.json")
            weights = protocol / locked["checkpoint"]
            scorer = locked["scorer"]
        lock = folder / "lock.json"
        locked = shared.read(lock)
        assert not locked["test_accessed"] and core.digest(weights) == locked["checkpoint_sha256"]
        records[name] = {"weights": str(weights), "lock": str(lock), "scorer": scorer,
                         "lock_sha256": core.digest(lock), "weights_sha256": core.digest(weights),
                         "code_sha256": core.digest(root / "experiment.py")}
    return records


@torch.inference_mode()
def score(rows, device, workers, models, anchor_locks, records):
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    output = {}
    for profile in PROFILES:
        values = {name: [] for name in (ANCHOR, *records)}
        for inputs in core.loader(blend.Evaluation(rows, profile), workers=workers, batch=8):
            images = inputs.to(device)
            regions = images[:, quadrants].flatten(0, 1)
            incumbent = 0.
            for name, model in models.items():
                scorer = records[name]["scorer"] if name in records else anchor_locks[name]["scorer"]
                probability = model(images).float().softmax(dim=1)[:, 1]
                if scorer == "quadrant_mean":
                    regional = model(regions).float().softmax(dim=1)[:, 1].reshape(len(images), 4)
                    probability = .5 * (probability + regional.mean(dim=1))
                else:
                    assert scorer == "grid16"
                probability = probability.double()
                if name in records:
                    values[name].append(probability.cpu().numpy())
                else:
                    incumbent = incumbent + blend.base.WEIGHTS[name] * probability
            values[ANCHOR].append(incumbent.cpu().numpy())
        output[profile] = {name: np.concatenate(parts) for name, parts in values.items()}
        assert all(v.shape == (len(rows),) and np.isfinite(v).all() for v in output[profile].values())
    return output


def options():
    for weights in blend.mix_options(tuple(SOURCES)):
        if weights.get(ANCHOR, 0.) >= .5:
            yield weights


def roc_views(values, labels, weights):
    return {name: float(roc_auc_score(labels, points))
            for name, points in blend.fused(values, weights).items()}


def develop(workers):
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models, locks, _, anchor_records = blend.load_members(device, {}, ())
    records = members()
    for name, source in SOURCES.items():
        root = HERE.parent / source
        source_code = load("model_" + name, root / "experiment.py")
        if name == "long_ema":
            model = source_code.base.build("full")
        elif name == "spatial_bag_curriculum":
            model = source_code.wave.build(name)
        else:
            model = source_code.build(name)
        state = torch.load(records[name]["weights"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"] if "weights" in state else state)
        models[name] = model.eval().to(device)

    rows = core.manifest(blend.FAMILY_ROOT)
    assert all(row["path"].startswith("dataset-new/dataset/train/") for row in rows)
    groups = {role: [row for row in rows if row["role"] == role]
              for role in ("select", "calibrate", "review")}
    assert [len(group) for group in groups.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    blend.PROTOCOL = PROTOCOL
    plan = {"views": PROFILES, "options": list(options()), "models": records, "anchor": anchor_records,
            "code": core.digest(Path(__file__)), "test_accessed": False,
            "review_gate": "improve mean AUROC with at most .01 loss on any view"}
    shared.create(PROTOCOL / "plan.json", plan)
    stage_scores = {}
    for role, group in groups.items():
        stage_scores[role] = score(group, device, workers, models, locks, records)
        blend.archive_development(role, group, stage_scores[role])
        print("scored", role, flush=True)
    select_labels = [row["label"] for row in groups["select"]]
    anchor = {ANCHOR: 1.}
    by_candidate = [(weights, roc_views(stage_scores["select"], select_labels, weights))
                    for weights in plan["options"]]
    selected, _ = max(by_candidate, key=lambda trial: (min(trial[1].values()),
                                                        np.mean(list(trial[1].values())),
                                                        trial[0].get(ANCHOR, 0.)))
    review_labels = [row["label"] for row in groups["review"]]
    anchor_review = roc_views(stage_scores["review"], review_labels, anchor)
    new_review = roc_views(stage_scores["review"], review_labels, selected)
    deltas = [new_review[view] - anchor_review[view] for view in PROFILES]
    # Review is a one-shot veto. It does not reopen the weight search.
    final = selected if min(deltas) >= -.01 and np.mean(deltas) > 0 else anchor
    if final == anchor:
        cutoff = shared.read(blend.BASE_LOCK)["thresholds"]["primary"]
    else:
        calibration = blend.fused(stage_scores["calibrate"], final)
        cutoff = core.calibrate_profiles([row["label"] for row in groups["calibrate"]],
                                         calibration)[0]["primary"]
    shared.create(PROTOCOL / "selection.json", {"trials": by_candidate, "selected": selected,
                                                 "anchor_review": anchor_review, "selected_review": new_review})
    shared.create(PROTOCOL / "lock.json", {"weights": final, "threshold": cutoff, "test_accessed": False,
                                           "plan_sha256": core.digest(PROTOCOL / "plan.json")})
    print("locked", final, cutoff, dict(zip(PROFILES, deltas, strict=True)), flush=True)


def evaluate():
    plan_path = PROTOCOL / "plan.json"
    plan = shared.read(plan_path)
    lock = shared.read(PROTOCOL / "lock.json")
    assert not lock["test_accessed"] and core.digest(plan_path) == lock["plan_sha256"]
    assert core.digest(Path(__file__)) == plan["code"] and members() == plan["models"]
    if lock["weights"] == {ANCHOR: 1.}:
        print("Development retained the incumbent.", flush=True)
        return
    assert core.digest(blend.BASE_LOCK) == plan["anchor"][ANCHOR]["lock"]
    shared.create(PROTOCOL / "test_evaluation_started.json",
                  {"lock_sha256": core.digest(PROTOCOL / "lock.json")})
    baseline = core.read_csv(blend.base.P / "test_scores.csv")
    ids = [row["image_id"] for row in baseline]
    labels = [int(row["label"]) for row in baseline]
    assert len(ids) == len(set(ids)) == 1000 and sum(labels) == 500
    scores = lock["weights"][ANCHOR] * np.array([float(row["candidate"]) for row in baseline])
    for name, weight in lock["weights"].items():
        if name == ANCHOR:
            continue
        folder = Path(plan["models"][name]["lock"]).parent
        rows = core.read_csv(folder / "test_scores.csv")
        assert ids == [row["image_id"] for row in rows] and labels == [int(row["label"]) for row in rows]
        scores += weight * np.array([float(row["score"]) for row in rows])
    result = core.metrics(labels, scores, lock["threshold"])
    shared.create(PROTOCOL / "test_results.json", result)
    core.write_csv(PROTOCOL / "test_scores.csv", [dict(image_id=i, score=float(s))
                                                 for i, s in zip(ids, scores, strict=True)])
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "evaluate", "check"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.workers)
    elif args.stage == "evaluate":
        evaluate()
    else:
        assert all(abs(sum(v.values()) - 1) < 1e-12 for v in options())
