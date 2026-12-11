"""Ablate downsampling placement and pixel statistics in the main detector."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "transfer263_20261211" / "experiment.py"
spec = importlib.util.spec_from_file_location("single_model_protocol", REFERENCE)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
rank, average = parent.rank, parent.average
wave, runner, core, ablation = parent.wave, parent.runner, parent.core, parent.ablation
PROTOCOL = HERE / "protocol"
ARMS = {
    "full": "complete main detector",
    "early_downsample": "first average pooling immediately after the entry convolution",
    "no_period": "omit the global and local periodicity statistics",
    "no_chroma": "omit chroma statistics",
    "no_pixel_stats": "omit periodicity and chroma statistics",
}


def without_period(_module, inputs):
    features, = inputs
    return (F.pad(features[..., :-6], (0, 6)),)


def build(arm):
    assert arm in ARMS
    model = rank.build(rank.ARM)
    if arm == "early_downsample":
        layers = list(model.features.children())
        first_pool = layers[2 + rank.stem.RESIDUAL_DEPTH]
        assert isinstance(first_pool.main[-1], nn.AvgPool2d)
        assert isinstance(first_pool.shortcut[0], nn.AvgPool2d)
        pool = first_pool.main[-1]
        first_pool.main[-1] = nn.Identity()
        first_pool.shortcut[0] = nn.Identity()
        model.features = nn.Sequential(*layers[:2], pool, *layers[2:])
    if arm in ("no_period", "no_pixel_stats"):
        assert torch.count_nonzero(model.grid_projection[-1].weight) == 0
        model.grid_projection.requires_grad_(False)
        model.evidence_head.register_forward_pre_hook(without_period)
    if arm in ("no_chroma", "no_pixel_stats"):
        model.detail_projection = None
    return model


def evaluate(arm, workers):
    device = ablation.use_cuda()
    torch.set_num_threads(4)
    results = PROTOCOL / arm / "average"
    results.mkdir(exist_ok=False)
    average.core, average.runner, average.ablation = core, runner, ablation
    average.raster = SimpleNamespace(PROTOCOL=PROTOCOL, ARM=arm, build=build)
    average.PROTOCOL = results
    model, checkpoints, weights = average.average(device, workers)
    rows = ablation.development_rows()
    calibration = [r for r in rows if r["role"] == "calibrate"]
    review = [r for r in rows if r["role"] == "review"]

    def score(samples, view):
        return runner.scorer_scores(model, device, samples, view, workers)[parent.SCORER]

    cal_scores = {view: score(calibration, view) for view in parent.VIEWS}
    cutoffs, objective = core.calibrate_profiles([r["label"] for r in calibration], cal_scores)
    threshold = cutoffs["primary"]
    lock = results / "lock.json"
    ablation.create_json(lock, {"arm": arm, "plan_sha256": core.digest(PROTOCOL / "plan.json"),
                                "weights_sha256": core.digest(weights), "source_checkpoints": checkpoints,
                                "scorer": parent.SCORER, "threshold": threshold,
                                "calibration_objective": objective, "test_accessed": False})
    ablation.create_json(results / "review.json", {
        view: core.metrics([r["label"] for r in review], score(review, view), threshold)
        for view in parent.VIEWS
    })
    ablation.create_json(results / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = ablation.reference_rows()
    values = score(test, "native")
    metrics = core.metrics([r["label"] for r in test], values, threshold)
    core.write_csv(results / "test_scores.csv", [
        {"image_id": r["image_id"], "score": float(value)} for r, value in zip(test, values, strict=True)
    ])
    ablation.create_json(results / "test_results.json", metrics)
    print(metrics, flush=True)


def check():
    torch.set_num_threads(2)
    x = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    baseline = build("full")
    early = build("early_downsample")
    assert sum(p.numel() for p in baseline.parameters()) == sum(p.numel() for p in early.parameters())
    with torch.no_grad():
        entry = early.features[:3](early.patch_features(x))
        assert entry.shape == (8, 16, 64, 64)
        assert early.features[3:](entry).shape == (8, 64, 8, 8)
    for arm in ARMS:
        model = build(arm)
        logits = model(x)
        assert logits.shape == (2, 2) and logits.isfinite().all()
        if arm in ("no_period", "no_pixel_stats"):
            v = torch.ones(2, 4, 254)
            masked, = without_period(None, (v,))
            assert masked[..., :-6].eq(1).all() and not torch.count_nonzero(masked[..., -6:])
            assert not model.grid_projection[-1].weight.requires_grad


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        runner.F = SimpleNamespace(cross_entropy=rank.ranking_loss)
        ablation.evaluate = evaluate

    def plan():
        record = original_plan()
        record.update({"scorer": parent.SCORER, "average_epochs": list(average.EPOCHS),
                       "average_decay": average.DECAY, "image_ranking_weight": rank.RANK_WEIGHT,
                       "image_ranking_margin": rank.MARGIN})
        for source in (REFERENCE, parent.RANK, rank.PARENT, parent.AVERAGE):
            record["source_sha256"][str(source.relative_to(runner.REPO))] = core.digest(source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=PROTOCOL, ARMS=ARMS, MIXED_REPLACEMENT={},
                         configure=configure, plan=plan, build=build, check_initialization=check,
                         __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
