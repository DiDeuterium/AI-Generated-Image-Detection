"""Select a constrained ensemble by cross-validated operating accuracy."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
FUSION = HERE.parent / "transfer103_20261209" / "experiment.py"
INCUMBENT = HERE.parent / "transfer130_20261209"
SOURCES = {"tempered_training_group_weights": "transfer129_20261209",
           "expanded_stem_long_ema": "transfer131_20261209",
           "expanded_residual_sam": "transfer132_20261209"}
ANCHOR = "current_ensemble"
STEM = "expanded_stem_average"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fusion = load("operating_accuracy_tools", FUSION)
blend, core, shared = fusion.blend, fusion.core, fusion.shared
VIEWS = fusion.PROFILES


def assets():
    previous = INCUMBENT / "protocol"
    lock = shared.read(previous / "lock.json")
    path = previous / "average.pt"
    assert not lock["test_accessed"] and core.digest(path) == lock["averaged_weights"]
    primary = {STEM: {"path": str(path), "sha256": core.digest(path), "lock": core.digest(previous / "lock.json"),
                       "calibrated_threshold": lock["thresholds"]["fusion"]}}
    for name, source in SOURCES.items():
        directory = HERE.parent / source / "protocol"
        if name == "expanded_stem_long_ema":
            folder = directory / "train" / name
            weight = folder / "average.pt"
            scorer = "quadrant_mean"
        else:
            folder = directory / name
            lock = shared.read(folder / "lock.json")
            weight = directory / lock["checkpoint"]
            scorer = lock["scorer"]
        lock_path = folder / "lock.json"
        lock = shared.read(lock_path)
        assert not lock["test_accessed"] and lock["checkpoint_sha256"] == core.digest(weight)
        primary[name] = {"path": str(weight), "sha256": core.digest(weight), "lock": core.digest(lock_path),
                         "scorer": scorer, "score_directory": str(folder)}
    return primary


def options():
    yield {ANCHOR: 1.}
    for name in SOURCES:
        for weight in (.20, .35):
            yield {ANCHOR: 1 - weight, name: weight}
    for i, a in enumerate(SOURCES):
        for b in list(SOURCES)[i + 1:]:
            yield {ANCHOR: .70, a: .15, b: .15}
    yield {ANCHOR: .70, **dict.fromkeys(SOURCES, .10)}


def load_models(device):
    original, original_locks, _, provenance = blend.load_members(device, {}, ())
    records = assets()
    models = {}
    stem = load("expanded_stem", HERE.parent / "transfer126_20261209" / "experiment.py")
    for name, record in records.items():
        if name == STEM:
            model = stem.build(stem.ARM)
        else:
            path = HERE.parent / SOURCES[name] / "experiment.py"
            module = load("member_" + name, path)
            if name == "tempered_training_group_weights":
                _, factors = module.group_factors()
                module.GROUP_WEIGHTS = tuple(factors.values())
            model = module.build(name)
        state = torch.load(record["path"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"] if "weights" in state else state)
        models[name] = model.to(device).eval()
    return original, original_locks, models, records, provenance


@torch.inference_mode()
def development_scores(rows, device, workers, incumbent, incumbent_locks, models, records):
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    result = {}

    def score(model, tiles, regional, scorer):
        values = model(tiles).float().softmax(dim=1)[:, 1]
        if scorer == "quadrant_mean":
            part = model(regional).float().softmax(dim=1)[:, 1].reshape(len(tiles), 4)
            values = .5 * (values + part.mean(dim=1))
        else:
            assert scorer == "grid16"
        return values.double()

    for profile in VIEWS:
        columns = {name: [] for name in (ANCHOR, *SOURCES)}
        for batch in core.loader(blend.Evaluation(rows, profile), workers=workers, batch=12):
            tiles = batch.to(device)
            regional = tiles[:, quadrants].flatten(0, 1)
            base = sum(blend.base.WEIGHTS[name] * score(model, tiles, regional, incumbent_locks[name]["scorer"])
                       for name, model in incumbent.items())
            expanded = score(models[STEM], tiles, regional, "quadrant_mean")
            columns[ANCHOR].append((.75 * base + .25 * expanded).cpu().numpy())
            for name in SOURCES:
                columns[name].append(score(models[name], tiles, regional, records[name]["scorer"]).cpu().numpy())
        result[profile] = {name: np.concatenate(chunks) for name, chunks in columns.items()}
        print("scored", profile, len(rows), flush=True)
    return result


def operating_accuracy(labels, predictions):
    return .5 * (predictions[labels == 1].mean() + (1 - predictions[labels == 0]).mean())


def fit_selection(data, labels, fitted_options, incumbent_cutoff):
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(labels, labels))
    diagnostics = []
    for weights in fitted_options:
        scores = blend.fused(data, weights)
        out_of_fold = {view: np.empty(len(labels), dtype=bool) for view in VIEWS}
        for training, held in folds:
            cutoff = incumbent_cutoff
            if weights != {ANCHOR: 1.}:
                cutoff, _ = core.calibrate_profiles(labels[training], {p: v[training] for p, v in scores.items()})
                cutoff = cutoff["primary"]
            for view, values in scores.items():
                out_of_fold[view][held] = values[held] >= cutoff
        result = {p: float(operating_accuracy(labels, values)) for p, values in out_of_fold.items()}
        diagnostics.append((weights, result))
    winner, _ = max(diagnostics, key=lambda pair: (min(pair[1].values()), np.mean(list(pair[1].values())),
                                                    pair[0][ANCHOR]))
    return winner, diagnostics


def run(workers):
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    incumbent, locks, models, records, original = load_models(device)
    cutoff = records[STEM]["calibrated_threshold"]
    all_rows = core.manifest(blend.FAMILY_ROOT)
    assert all(r["path"].startswith("dataset-new/dataset/train/") for r in all_rows)
    groups = {role: [r for r in all_rows if r["role"] == role]
              for role in ("select", "calibrate", "review")}
    assert [len(rows) for rows in groups.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    blend.PROTOCOL = PROTOCOL
    plan_path = PROTOCOL / "plan.json"
    plan = {"models": records, "original": original, "views": list(VIEWS), "trials": list(options()),
            "code": core.digest(Path(__file__)), "validation_folds": 4, "test_accessed": False}
    shared.create(plan_path, plan)
    data, truth = {}, {}
    for role, rows in groups.items():
        data[role] = development_scores(rows, device, workers, incumbent, locks, models, records)
        truth[role] = np.asarray([r["label"] for r in rows])
        blend.archive_development(role, rows, data[role])
    chosen, diagnostics = fit_selection(data["select"], truth["select"], plan["trials"], cutoff)
    original_weights = {ANCHOR: 1.}
    new_cutoff = cutoff
    if chosen != original_weights:
        limits, _ = core.calibrate_profiles(truth["calibrate"], blend.fused(data["calibrate"], chosen))
        new_cutoff = limits["primary"]
    before = {p: operating_accuracy(truth["review"], s[ANCHOR] >= cutoff) for p, s in data["review"].items()}
    after = {p: operating_accuracy(truth["review"], s >= new_cutoff)
             for p, s in blend.fused(data["review"], chosen).items()}
    use_challenger = min(after.values()) >= min(before.values()) - .005
    use_challenger = use_challenger and np.mean(list(after.values())) > np.mean(list(before.values()))
    weights = chosen if use_challenger else original_weights
    threshold = new_cutoff if use_challenger else cutoff
    shared.create(PROTOCOL / "selection.json", {"cross_validation": diagnostics, "winner": chosen,
                                                 "review_incumbent": before, "review_challenger": after})
    lock_path = PROTOCOL / "lock.json"
    shared.create(lock_path, {"weights": weights, "threshold": threshold, "test_accessed": False,
                               "plan_sha256": core.digest(plan_path)})
    print("locked", weights, threshold, flush=True)
    if weights == original_weights:
        return
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock_path)})
    score_files = {name: Path(records[name]["score_directory"]) / "test_scores.csv" for name in SOURCES}
    score_files[ANCHOR] = INCUMBENT / "protocol" / "fusion_scores.csv"
    reference = core.read_csv(blend.base.P / "test_scores.csv")
    ids = [r["image_id"] for r in reference]
    labels = [int(r["label"]) for r in reference]
    assert len(ids) == len(set(ids)) == 1000 and sum(labels) == 500
    probabilities = np.zeros(len(ids))
    for name, weight in weights.items():
        rows = core.read_csv(score_files[name])
        assert ids == [r["image_id"] for r in rows]
        probabilities += weight * np.asarray([float(r["score"]) for r in rows])
    metrics = core.metrics(labels, probabilities, threshold)
    shared.create(PROTOCOL / "test_results.json", metrics)
    core.write_csv(PROTOCOL / "test_scores.csv", [dict(image_id=i, score=float(p))
                                                 for i, p in zip(ids, probabilities, strict=True)])
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
