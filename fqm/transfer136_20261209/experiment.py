"""Evaluate late averaging for the paired-ranking model."""

import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
RANK = HERE.parent / "transfer134_20261209" / "experiment.py"
PREVIOUS = HERE.parent / "transfer130_20261209" / "protocol"
AVERAGE = HERE.parent / "transfer121_20261209" / "experiment.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rank = load("paired_ranking_model", RANK)
average = load("locked_averager", AVERAGE)
core, runner, ablation, base = rank.core, rank.runner, rank.wave.ablation, rank.wave.base
PARENT_PROTOCOL = RANK.parent / "protocol"
VIEWS = ablation.CAL_PROFILES


def recipe():
    return {"epochs": list(average.EPOCHS), "decay": average.DECAY,
            "fusion_weight": .5, "fusion_member_scorer": "quadrant_mean", "profiles": list(VIEWS),
            "parent_plan": core.digest(PARENT_PROTOCOL / "plan.json"),
            "prior_fusion_lock": core.digest(PREVIOUS / "lock.json"), "code": core.digest(Path(__file__)),
            "test_accessed": False}


def run(workers):
    plan_path = PROTOCOL / "plan.json"
    assert recipe() == ablation.read_json(plan_path)
    device = ablation.use_cuda()
    torch.set_num_threads(4)
    base.configure()
    runner.CONFIG["arms"] = {rank.ARM: base.AUGMENTATION}
    average.core, average.runner, average.ablation = core, runner, ablation
    average.raster = SimpleNamespace(PROTOCOL=PARENT_PROTOCOL, ARM=rank.ARM, build=rank.build)
    average.PROTOCOL = PROTOCOL
    model, sources, weights = average.average(device, workers)
    previous_lock = ablation.read_json(PREVIOUS / "lock.json")
    assert core.digest(PREVIOUS / "average.pt") == previous_lock["averaged_weights"]
    prior_stem = rank.stem.build(rank.stem.ARM).to(device)
    prior_stem.load_state_dict(torch.load(PREVIOUS / "average.pt", map_location=device, weights_only=True))
    prior_stem.eval()
    anchor, anchor_locks, _, anchor_records = average.blend.load_members(device, {}, ())

    def scores(rows, profile):
        rank_scores = runner.scorer_scores(model, device, rows, profile, workers)
        prior = runner.scorer_scores(prior_stem, device, rows, profile, workers)["quadrant_mean"]
        base_scores = average.blend.base.scores(anchor, anchor_locks, rows, profile, device, workers)[1]
        incumbent = .75 * base_scores + .25 * prior
        return {"rank_grid": rank_scores["grid16"], "rank_quadrant": rank_scores["quadrant_mean"],
                "fixed_fusion": .5 * incumbent + .5 * rank_scores["quadrant_mean"]}

    rows = ablation.development_rows()
    calibration = [r for r in rows if r["role"] == "calibrate"]
    review = [r for r in rows if r["role"] == "review"]
    predictions = {profile: scores(calibration, profile) for profile in VIEWS}
    thresholds = {name: core.calibrate_profiles([r["label"] for r in calibration],
                                               {p: v[name] for p, v in predictions.items()})[0]["primary"]
                  for name in next(iter(predictions.values()))}
    report = {p: {n: core.metrics([r["label"] for r in review], values, thresholds[n])
                  for n, values in scores(review, p).items()} for p in VIEWS}
    ablation.create_json(PROTOCOL / "review.json", report)
    lock = PROTOCOL / "lock.json"
    ablation.create_json(lock, {"plan_sha256": core.digest(plan_path), "avg_source_weights": sources,
                                "avg_weights_sha256": core.digest(weights), "anchor_models": anchor_records,
                                "thresholds": thresholds, "test_accessed": False})
    ablation.create_json(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = ablation.reference_rows()
    results = {}
    for name, values in scores(test, "native").items():
        results[name] = core.metrics([r["label"] for r in test], values, thresholds[name])
        core.write_csv(PROTOCOL / f"{name}_scores.csv", [dict(image_id=r["image_id"], score=float(s))
                                                         for r, s in zip(test, values, strict=True)])
    ablation.create_json(PROTOCOL / "test_results.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "freeze":
        PROTOCOL.mkdir(exist_ok=True)
        ablation.create_json(PROTOCOL / "plan.json", recipe())
    else:
        run(args.workers)
