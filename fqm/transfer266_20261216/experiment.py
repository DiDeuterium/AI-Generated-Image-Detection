"""Four additional single-component ablations using the Table 3 protocol."""
import importlib.util
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "transfer265_20261211" / "experiment.py"
spec = importlib.util.spec_from_file_location("table3", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
ARMS = {
    "rgb_only": "RGB-only CNN input; retain the separate statistics branches",
    "no_correlation": "zero the 120 channel correlations; keep means and standard deviations",
    "uniform_pool": "replace learned patch weights with uniform weights",
    "no_local_evidence": "disable the local logit correction",
}


class RGBOnly(base.rank.stem.ResidualTexture):
    def patch_features(self, views):
        rgb = views.flatten(0, 1).float() / 255 - .5
        return F.pad(rgb, (0, 0, 0, 0, 0, 21))


def build(arm):
    assert arm in ARMS
    if arm == "rgb_only":
        model = RGBOnly()
        model.high_pass.requires_grad_(False)
        return model
    model = base.rank.build(base.rank.ARM)
    if arm == "no_correlation":
        # A zero projection yields zero normalized correlations for every patch.
        model.projection.requires_grad_(False)
        model.projection.weight.zero_()
    elif arm == "uniform_pool":
        model.attention.requires_grad_(False)
        assert all(p.count_nonzero() == 0 for p in model.attention.parameters())
    elif arm == "no_local_evidence":
        assert model.evidence_gain.item() == 0
        model.evidence_gain.requires_grad_(False)
        model.evidence_head.requires_grad_(False)
    return model


def check():
    torch.set_num_threads(2)
    x = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    for arm in ARMS:
        model = build(arm)
        features = []
        model.attention.register_forward_pre_hook(lambda _, args: features.append(args[0].detach()))
        logits = model(x)
        assert logits.shape == (2, 2) and logits.isfinite().all()
        patches, = features
        assert patches.shape == (2, 4, 248) and patches[..., :128].count_nonzero()
        if arm == "rgb_only":
            encoded = model.patch_features(x)
            torch.testing.assert_close(encoded[:, :3], x.flatten(0, 1).float() / 255 - .5)
            assert encoded[:, 3:].count_nonzero() == 0
        if arm == "no_correlation":
            assert patches[..., 128:].count_nonzero() == 0
        loss = base.rank.ranking_loss(logits, torch.tensor([0, 1]))
        loss.backward()
        assert model.features[0][0].weight.grad.isfinite().all()
        print(arm, "passed", flush=True)


if __name__ == "__main__":
    # Reuse Table 3 training, EMA, calibration and evaluation with isolated paths.
    original_plan = base.wave.plan

    def plan():
        record = original_plan()
        record["source_sha256"][str(SOURCE.relative_to(base.runner.REPO))] = base.core.digest(SOURCE)
        return record

    base.wave.plan = plan
    base.HERE, base.PROTOCOL = HERE, HERE / "protocol"
    base.__file__ = __file__
    base.ARMS, base.build, base.check = ARMS, build, check
    base.main()
