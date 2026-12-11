"""Train one main detector with independently sampled four-way augmentation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RANK = ROOT / "transfer134_20261209" / "experiment.py"
AVERAGE = ROOT / "transfer121_20261209" / "experiment.py"
PROTOCOL = HERE / "protocol"
ARM = "four_path_single_model"
PATHS = ("scale_then_jpeg", "random_scale_and_jpeg", "original", "strong_scale_then_jpeg")
PROBABILITIES = (.65, .10, .10, .15)
STRONG_SIDE = (368, 401)
STRONG_QUALITY = (72, 86)
SCORER = "quadrant_mean"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rank = load("main_ranker", RANK)
average = load("late_weight_average", AVERAGE)
wave, core, runner = rank.wave, rank.core, rank.runner
base, ablation = wave.base, wave.ablation
VIEWS = ablation.CAL_PROFILES


def render(row, epoch, index):
    image = core.open_rgb(row)
    seed = core.seed_int("four-path-image-v1", runner.CONFIG["seed"], epoch, row["image_id"])
    rng = np.random.default_rng(seed)
    path = rng.choice(PATHS, p=PROBABILITIES)
    if path == "scale_then_jpeg":
        quality = int(rng.integers(*base.AUGMENTATION["quality"]))
        return runner.chain(image, runner.group_side(row, quality, epoch, index, 0), quality)
    if path == "random_scale_and_jpeg":
        return runner.process_legacy(image, runner.legacy_parameters(seed))
    if path == "strong_scale_then_jpeg":
        return runner.chain(image, int(rng.integers(*STRONG_SIDE)), int(rng.integers(*STRONG_QUALITY)))
    return image


class Training(base.Training):
    def __getitem__(self, index):
        crop_seed = core.seed_int("crop-v1", self.epoch, index)
        count = runner.CONFIG["patches_per_image"]
        return np.stack([
            core.patches(render(group[order[index]], self.epoch, index), seed=crop_seed, count=count)
            for group, order in zip(self.groups, self.orders, strict=True)
        ])


def build(arm):
    assert arm == ARM
    return rank.build(rank.ARM)


def evaluate(arm, workers):
    assert arm == ARM
    device = ablation.use_cuda()
    torch.set_num_threads(4)
    results = PROTOCOL / "single_model"
    results.mkdir(exist_ok=False)
    average.core, average.runner, average.ablation = core, runner, ablation
    average.raster = SimpleNamespace(PROTOCOL=PROTOCOL, ARM=arm, build=build)
    average.PROTOCOL = results
    model, checkpoints, weights = average.average(device, workers)
    rows = ablation.development_rows()
    calibration = [r for r in rows if r["role"] == "calibrate"]
    review = [r for r in rows if r["role"] == "review"]

    def score(samples, view):
        return runner.scorer_scores(model, device, samples, view, workers)[SCORER]

    cal_scores = {view: score(calibration, view) for view in VIEWS}
    cutoffs, objective = core.calibrate_profiles([r["label"] for r in calibration], cal_scores)
    threshold = cutoffs["primary"]
    lock_file = results / "lock.json"
    ablation.create_json(lock_file, {
        "plan_sha256": core.digest(PROTOCOL / "plan.json"), "weights_sha256": core.digest(weights),
        "source_checkpoints": checkpoints, "scorer": SCORER, "threshold": threshold,
        "calibration_objective": objective, "test_accessed": False,
    })
    ablation.create_json(results / "review.json", {
        view: core.metrics([r["label"] for r in review], score(review, view), threshold)
        for view in VIEWS
    })
    ablation.create_json(results / "test_evaluation_started.json", {"lock_sha256": core.digest(lock_file)})
    test = ablation.reference_rows()
    values = score(test, "native")
    metrics = core.metrics([r["label"] for r in test], values, threshold)
    core.write_csv(results / "test_scores.csv", [
        {"image_id": r["image_id"], "score": float(value)} for r, value in zip(test, values, strict=True)
    ])
    ablation.create_json(results / "test_results.json", metrics)
    print(metrics, flush=True)


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        runner.PairedTraining = Training
        runner.F = SimpleNamespace(cross_entropy=rank.ranking_loss)
        ablation.evaluate = evaluate

    def plan():
        record = original_plan()
        record.update({
            "training_paths": dict(zip(PATHS, PROBABILITIES, strict=True)),
            "path_sampling": "independent per image and epoch, common probabilities for both labels",
            "strong_side_inclusive": [STRONG_SIDE[0], STRONG_SIDE[1] - 1],
            "strong_jpeg_quality_inclusive": [STRONG_QUALITY[0], STRONG_QUALITY[1] - 1],
            "ranking_margin": rank.MARGIN, "ranking_weight": rank.RANK_WEIGHT,
            "scorer": SCORER, "average_epochs": list(average.EPOCHS), "average_decay": average.DECAY,
            "initialization": "random", "trained_models": 1,
        })
        for source in (RANK, rank.PARENT, AVERAGE):
            record["source_sha256"][str(source.relative_to(runner.REPO))] = core.digest(source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=PROTOCOL, ARMS={ARM: "one model with four independent paths"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=rank.check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
