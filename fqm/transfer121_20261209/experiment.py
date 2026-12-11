"""Average the fixed late full-raster trajectory and test independent fusion."""

import argparse
import importlib.util
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
RASTER = HERE.parent / "transfer120_20261209" / "experiment.py"
BLEND = HERE.parent / "transfer83_20261208" / "experiment.py"
EPOCHS = tuple(range(17, 25))
DECAY = .75
ANCHOR_WEIGHT = .5


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


raster = load("full_raster_model", RASTER)
blend = load("incumbent_models", BLEND)
core, runner, ablation = raster.core, raster.runner, raster.ablation
VIEWS = ablation.CAL_PROFILES


def plan():
    return {"epochs": list(EPOCHS), "decay": DECAY, "anchor_weight": ANCHOR_WEIGHT,
            "scorer": raster.SCORER, "parent_plan": core.digest(raster.PROTOCOL / "plan.json"),
            "anchor_plan": core.digest(blend.base.P / "plan.json"),
            "anchor_lock": core.digest(blend.BASE_LOCK),
            "development_views": list(VIEWS), "code": core.digest(Path(__file__)), "test_accessed": False}


@torch.no_grad()
def average(device, workers):
    parent = raster.PROTOCOL
    training = parent / raster.ARM / raster.ARM
    control_lock = ablation.read_json(parent / raster.ARM / "lock.json")
    bound = sum(DECAY ** (EPOCHS[-1] - epoch) for epoch in EPOCHS)
    weights = {}
    sources = {}
    for epoch in EPOCHS:
        path = training / f"epoch-{epoch:02d}.pt"
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        assert bundle["epoch"] == epoch and bundle["config_sha256"] == control_lock["config_sha256"]
        coefficient = DECAY ** (EPOCHS[-1] - epoch) / bound
        sources[epoch] = core.digest(path)
        for name, value in bundle["weights"].items():
            if value.is_floating_point():
                if name not in weights:
                    weights[name] = torch.zeros_like(value, dtype=torch.float64)
                weights[name].add_(value, alpha=coefficient)
            else:
                weights[name] = value
    model = raster.build(raster.ARM).to(device)
    model.load_state_dict(weights)
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    rows = ablation.development_rows()
    training_rows = [r for r in rows if r["role"] == "train"]
    dataset = runner.PairedTraining(training_rows, EPOCHS[-1], raster.ARM)
    count = 0
    for clean in core.loader(dataset, workers=workers, batch=runner.CONFIG["batch_images"] // 2):
        images = clean.flatten(0, 1).to(device, non_blocking=True)
        model(images)
        count += len(images)
    assert count == 6400
    model.eval()
    path = PROTOCOL / "average.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    return model, sources, path


def scores(model, anchor, locks, rows, profile, device, workers):
    main = runner.predict(model, rows, profile, device, workers)
    original = blend.base.scores(anchor, locks, rows, profile, device, workers)[1]
    return {"whole_raster_average": main,
            "hybrid": ANCHOR_WEIGHT * original + (1 - ANCHOR_WEIGHT) * main}


def run(workers):
    plan_path = PROTOCOL / "plan.json"
    assert plan() == ablation.read_json(plan_path)
    device = ablation.use_cuda()
    torch.set_num_threads(4)
    raster.wave.base.configure()
    core.patches = raster.whole_view
    runner.CONFIG["arms"] = {raster.ARM: raster.wave.base.AUGMENTATION}
    model, sources, weights = average(device, workers)
    anchor, locks, _, records = blend.load_members(device, {}, ())
    rows = ablation.development_rows()
    members = ("whole_raster_average", "hybrid")

    def predict(samples, profile):
        return scores(model, anchor, locks, samples, profile, device, workers)

    calibration = [r for r in rows if r["role"] == "calibrate"]
    labels = [r["label"] for r in calibration]
    predictions = {profile: predict(calibration, profile) for profile in VIEWS}
    thresholds = {name: core.calibrate_profiles(labels, {p: values[name] for p, values in predictions.items()})[0]
                  for name in members}
    review = [r for r in rows if r["role"] == "review"]
    labels = [r["label"] for r in review]
    review_report = {p: {n: core.metrics(labels, s, thresholds[n]["primary"])
                         for n, s in predict(review, p).items()} for p in VIEWS}
    ablation.create_json(PROTOCOL / "review.json", review_report)
    lock_path = PROTOCOL / "lock.json"
    ablation.create_json(lock_path, {"plan_sha256": core.digest(plan_path), "weights_sha256": core.digest(weights),
                                     "source_weights": sources, "incumbent": records, "thresholds": thresholds,
                                     "test_accessed": False})
    ablation.create_json(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock_path)})
    test = ablation.reference_rows()
    output = predict(test, "native")
    metrics = {n: core.metrics([r["label"] for r in test], p, thresholds[n]["primary"]) for n, p in output.items()}
    ablation.create_json(PROTOCOL / "test_results.json", metrics)
    for name in members:
        core.write_csv(PROTOCOL / f"{name}_scores.csv",
                       [dict(image_id=r["image_id"], score=float(p)) for r, p in zip(test, output[name], strict=True)])
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "freeze":
        PROTOCOL.mkdir(exist_ok=True)
        ablation.create_json(PROTOCOL / "plan.json", plan())
    else:
        run(args.workers)
