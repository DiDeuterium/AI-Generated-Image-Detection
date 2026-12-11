"""Ablate the first downsampling location and pixel-statistic projections."""
import argparse
import importlib.util
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
P = HERE / "protocol"
HARNESS = HERE.parent / "augmentation_ablation" / "experiment.py"
spec = importlib.util.spec_from_file_location("ablation_harness", HARNESS)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)
runner = ablation.runner
core = ablation.core
Training = runner.PairedTraining
ARMS = ("full", "early_stride", "no_pixel_projections")
METHODS = {
    "full": "downsample after the first residual block; retain both statistical projections",
    "early_stride": "set the entry convolution to stride 2; remove first residual block subsampling",
    "no_pixel_projections": "zero and freeze the period and chroma projections; retain local evidence",
}
AUGMENTATION = {"branch": (.80, .10, .10), "quality": (71, 82)}


def build(arm, objective="patch_evidence", detail="chroma", backbone="delayed_stride"):
    model = runner.PixelTexture(objective=objective, detail_family=detail, backbone=backbone)
    if arm == "early_stride":
        model.features[0][0].stride = (2, 2)
        model.features[1].downsample_after = False
    if arm == "no_pixel_projections":
        for projection in (model.grid_projection, model.detail_projection):
            last = projection[-1]
            assert last.bias is None and torch.count_nonzero(last.weight) == 0
            projection.requires_grad_(False)
    return model


def plan():
    configuration = ablation.plan()
    configuration.update({"arms": METHODS, "augmentation": {
        "probabilities": list(AUGMENTATION["branch"]),
        "quality_inclusive": [71, 81],
        "path": "source-group Lanczos → JPEG 4:2:0 → Lanczos, plus original and legacy views",
    }})
    for path in (Path(__file__), HERE / "job.sbatch"):
        configuration["source_sha256"][str(path.relative_to(runner.REPO))] = core.digest(path)
    return configuration


def configure():
    ablation.P = P
    ablation.ARMS = ARMS
    ablation.METHODS = METHODS
    ablation.configure()
    runner.PairedTraining = Training
    runner.CONFIG["arms"] = {arm: AUGMENTATION for arm in ARMS}
    runner.build = build


@torch.no_grad()
def check_design():
    torch.set_num_threads(2)
    models = {}
    for arm in ARMS:
        torch.manual_seed(42)
        models[arm] = build(arm).eval()
    full, early, no_stats = (models[arm] for arm in ARMS)
    patches = torch.randint(0, 256, (1, 4, 3, 128, 128), dtype=torch.uint8)
    assert full.features[0][0].stride == (1, 1) and full.features[1].downsample_after
    assert early.features[0][0].stride == (2, 2) and not early.features[1].downsample_after
    for model in models.values():
        assert model.features(model.patch_features(patches)).shape == (4, 64, 8, 8)
    for name, tensor in full.state_dict().items():
        torch.testing.assert_close(tensor, early.state_dict()[name])
        torch.testing.assert_close(tensor, no_stats.state_dict()[name])
    for module in (no_stats.grid_projection, no_stats.detail_projection):
        assert all(not parameter.requires_grad for parameter in module.parameters())
        assert torch.count_nonzero(module[-1].weight) == 0
    assert all(parameter.requires_grad for parameter in no_stats.evidence_head.parameters())
    assert no_stats.evidence_gain.requires_grad
    torch.testing.assert_close(full(patches), no_stats(patches))
    print("All three variants passed initialization, feature-shape and evidence-head checks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "smoke", "train", "evaluate"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configure()
    if args.stage == "freeze":
        check_design()
        P.mkdir(exist_ok=True)
        ablation.create_json(P / "plan.json", plan())
        return
    if args.arm is None:
        parser.error(f"{args.stage} requires an arm")
    assert ablation.read_json(P / "plan.json") == plan()
    if args.stage == "evaluate":
        ablation.evaluate(args.arm, args.workers)
    else:
        runner.train(args.arm, args.workers, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
