"""Select a blend using development scores before inspecting frozen test scores."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = HERE / "protocol"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = load("dev_replay", ROOT / "transfer81_20261208" / "development_replay.py")
base = replay.replay
core, shared = replay.core, replay.shared
wave80 = load("phase_wave", ROOT / "transfer80_20261208" / "experiment.py")
wave82 = load("state_wave", ROOT / "transfer82_20261208" / "experiment.py")
ANCHOR = "baseline"
ARMS = {
    **{name: (wave80.HERE, wave80) for name in wave80.ARMS},
    **{name: (wave82.HERE, wave82) for name in wave82.METHODS},
}
FIT_VIEWS = ("shared", "resize_only", "native", "gap1", "gap2", "gap3")
LOCK_VIEWS = ("native", "gap1", "gap2", "gap3", "codec_bridge", "shared", "resize_only")
TRIAL_WEIGHTS = (.10, .25, .50, 1.)
FAMILY_ROOT = replay.train.CORE_DIR / "protocol"
BASE_LOCK = base.P / "lock.json"


class Evaluation(replay.Evaluation):
    def __getitem__(self, index):
        if self.profile != "resize_only":
            return super().__getitem__(index)
        row = self.rows[index]
        image = core.open_rgb(row)
        rng = np.random.default_rng(core.seed_int("shared-texture-conditions-v1", row["image_id"]))
        side = int(rng.integers(300, 513))
        image = image.resize((side, side), replay.train.LANCZOS).resize((512, 512), replay.train.LANCZOS)
        return core.patches(image, grid_points=4)


def member_paths():
    return {name: root / "protocol" / name for name, (root, _) in ARMS.items()
            if (root / "protocol" / name / "lock.json").is_file()
            and (root / "protocol" / name / "test_scores.csv").is_file()}


def load_members(device, folders, model_pattern):
    assert model_pattern == tuple(folders)
    plan, locks, bundles = base.inputs()
    assert plan == shared.read(base.P / "plan.json")
    bundles[base.ANCHOR] = base.R66 / "protocol" / "average.pt"
    anchor = {}
    candidates = {}
    records = {ANCHOR: {"lock": core.digest(BASE_LOCK), "recipe": core.digest(base.P / "recipe.json")}}
    for name, checkpoint in bundles.items():
        assert core.digest(checkpoint) == plan["models"][name]["sha256"]
        model = replay.train.build(base.ANCHOR)
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(bundle if name == base.ANCHOR else bundle["weights"])
        anchor[name] = model.to(device).eval()
    for name, path in folders.items():
        source, wave = ARMS[name]
        lock = shared.read(path / "lock.json")
        assert lock["scorer"] == "grid16" and lock["test_accessed"] is False
        checkpoint = source / "protocol" / lock["checkpoint"]
        assert core.digest(checkpoint) == lock["checkpoint_sha256"]
        model = wave.build(name)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["config_sha256"] == lock["config_sha256"]
        model.load_state_dict(state["weights"])
        candidates[name] = model.to(device).eval()
        records[name] = {"lock": core.digest(path / "lock.json"), "checkpoint": lock["checkpoint_sha256"]}
    return anchor, locks, candidates, records


@torch.inference_mode()
def score(rows, profiles, device, workers, anchor, locks, candidates):
    names = (ANCHOR, *candidates)
    output = {}
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    for profile in profiles:
        by_model = {name: [] for name in names}
        dataset = Evaluation(rows, profile)
        for pixels in core.loader(dataset, workers=workers, batch=12):
            pixels = pixels.to(device)
            regional = pixels[:, quadrants].flatten(0, 1)
            main = 0.
            for name, model in anchor.items():
                values = model(pixels).float().softmax(dim=1)[:, 1]
                if locks[name]["scorer"] == "quadrant_mean":
                    region = model(regional).float().softmax(dim=1)[:, 1].reshape(len(pixels), 4)
                    values = .5 * (values + region.mean(dim=1))
                main = main + base.WEIGHTS[name] * values
            by_model[ANCHOR].extend(main.cpu().tolist())
            for name, model in candidates.items():
                values = model(pixels).float().softmax(dim=1)[:, 1]
                by_model[name].extend(values.cpu().tolist())
        output[profile] = {name: np.asarray(values) for name, values in by_model.items()}
        assert all(np.isfinite(x).all() and x.shape == (len(rows),) for x in output[profile].values())
        print("scored", profile, len(rows), flush=True)
    return output


def archive_development(role, rows, scores):
    arrays = {f"{view}__{name}": values
              for view, members in scores.items() for name, values in members.items()}
    with (PROTOCOL / f"{role}_scores.npz").open("xb") as handle:
        np.savez_compressed(handle, image_ids=[row["image_id"] for row in rows],
                            labels=[row["label"] for row in rows], **arrays)


def fused(scores, mix):
    return {view: sum(values[name] * weight for name, weight in mix.items())
            for view, values in scores.items()}


def mix_options(members):
    yield {ANCHOR: 1.}
    for name in members:
        for weight in TRIAL_WEIGHTS:
            yield {ANCHOR: 1. - weight, name: weight}
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            yield {ANCHOR: .60, a: .20, b: .20}
    if members:
        yield {ANCHOR: .50, **dict.fromkeys(members, .50 / len(members))}


def development(workers):
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    folders = member_paths()
    assert folders, "No locked models"
    anchor, locks, candidates, records = load_members(device, folders, tuple(folders))
    rows = core.manifest(FAMILY_ROOT)
    assert all(row["path"].startswith("dataset-new/dataset/train/") for row in rows)
    groups = {name: [row for row in rows if row["role"] == name] for name in ("select", "calibrate", "review")}
    assert [len(x) for x in groups.values()] == [800, 400, 400]
    assert all(len({r["image_id"] for r in g}) == len(g) for g in groups.values())
    PROTOCOL.mkdir(exist_ok=True)
    plan = {
        "fit_views": list(FIT_VIEWS), "calibration_views": list(LOCK_VIEWS),
        "fit_candidates": list(mix_options(tuple(candidates))), "models": records,
        "manifest_sha256": core.digest(FAMILY_ROOT / "manifest.csv"),
        "source_sha256": core.digest(Path(__file__)),
        "test_scores_not_read": True,
    }
    shared.create(PROTOCOL / "plan.json", plan)
    data = score(groups["select"], FIT_VIEWS, device, workers, anchor, locks, candidates)
    archive_development("select", groups["select"], data)
    labels = [r["label"] for r in groups["select"]]
    trials = []
    for weights in plan["fit_candidates"]:
        auc = {view: float(roc_auc_score(labels, values))
               for view, values in fused(data, weights).items()}
        trials.append({"weights": weights, "auc": auc, "worst": min(auc.values()),
                       "average": float(np.mean(list(auc.values())))})
    selected = max(trials, key=lambda item: (item["worst"], item["average"], item["weights"].get(ANCHOR, 0)))
    composition = {k: v for k, v in selected["weights"].items() if v > 0}
    shared.create(PROTOCOL / "selection.json", {"winner": selected, "trials": trials})
    data = score(groups["calibrate"], LOCK_VIEWS, device, workers, anchor, locks, candidates)
    archive_development("calibrate", groups["calibrate"], data)
    if composition == {ANCHOR: 1.}:
        cutoff = shared.read(BASE_LOCK)["thresholds"]["primary"]
    else:
        cutoff = core.calibrate_profiles([r["label"] for r in groups["calibrate"]],
                                         fused(data, composition))[0]["primary"]
    lock = {
        "weights": composition, "threshold": cutoff, "plan_sha256": core.digest(PROTOCOL / "plan.json"),
        "test_scores_not_read": True,
    }
    shared.create(PROTOCOL / "lock.json", lock)
    data = score(groups["review"], LOCK_VIEWS, device, workers, anchor, locks, candidates)
    archive_development("review", groups["review"], data)
    labels = [r["label"] for r in groups["review"]]
    anchor_cutoff = shared.read(BASE_LOCK)["thresholds"]["primary"]
    score_by_view = fused(data, composition)
    report = {view: {"baseline": core.metrics(labels, values[ANCHOR], anchor_cutoff),
                     "selected": core.metrics(labels, score_by_view[view], cutoff)}
              for view, values in data.items()}
    shared.create(PROTOCOL / "review.json", report)
    print("locked", lock, flush=True)


def evaluate():
    plan_file = PROTOCOL / "plan.json"
    plan = shared.read(plan_file)
    lock = shared.read(PROTOCOL / "lock.json")
    assert lock["plan_sha256"] == core.digest(plan_file) and lock["test_scores_not_read"]
    assert (PROTOCOL / "review.json").is_file()
    if lock["weights"] == {ANCHOR: 1.}:
        print("The fixed baseline was selected.", flush=True)
        return
    shared.create(PROTOCOL / "test_evaluation_started.json",
                  {"lock_sha256": core.digest(PROTOCOL / "lock.json")})
    assert core.digest(BASE_LOCK) == plan["models"][ANCHOR]["lock"]
    baseline = core.read_csv(base.P / "test_scores.csv")
    ids = [r["image_id"] for r in baseline]
    assert len(ids) == len(set(ids)) == 1000
    labels = [int(r["label"]) for r in baseline]
    assert sum(labels) == 500
    raw = {ANCHOR: np.array([float(r["candidate"]) for r in baseline])}
    for name in lock["weights"]:
        if name == ANCHOR:
            continue
        folder = ARMS[name][0] / "protocol" / name
        assert core.digest(folder / "lock.json") == plan["models"][name]["lock"]
        rows = core.read_csv(folder / "test_scores.csv")
        assert [r["image_id"] for r in rows] == ids
        np.testing.assert_array_equal([int(r["label"]) for r in rows], labels)
        raw[name] = np.array([float(r["score"]) for r in rows])
    probs = sum(raw[name] * weight for name, weight in lock["weights"].items())
    result = core.metrics(labels, probs, lock["threshold"])
    shared.create(PROTOCOL / "test_results.json", result)
    core.write_csv(PROTOCOL / "test_scores.csv", [dict(image_id=i, label=y, score=float(s))
                                                 for i, y, s in zip(ids, labels, probs, strict=True)])
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("development", "evaluate"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.stage == "development":
        development(args.workers)
    else:
        evaluate()
