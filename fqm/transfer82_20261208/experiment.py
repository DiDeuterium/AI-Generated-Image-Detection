"""Train complementary residual and spatial-state texture detectors from scratch."""

import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "transfer80_20261208" / "experiment.py"
spec = importlib.util.spec_from_file_location("texture_wave80", PREVIOUS)
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)
sys.path.insert(0, str(HERE.parent))
from ssd.efficientvim import EfficientViMBlock

METHODS = {
    "multiscale_residual": "fill the two unused RGB triplets with normalized cross-axis residuals",
    "spatial_state": "mix long-range positions at 16x16 and 8x8 while retaining the first two CNN stages",
}


class MultiscaleResidual(wave.runner.PixelTexture):
    @staticmethod
    def directional_residual(pixels, shift):
        size = pixels.shape[-1]
        padded = F.pad(pixels, (shift, 0, shift, 0), mode="reflect")
        xp = padded[..., shift:, :size]
        yp = padded[..., :size, shift:]
        xyp = padded[..., :size, :size]
        residual = pixels - xp - yp + xyp
        energy = F.avg_pool2d(residual.square(), 9, stride=1, padding=4, count_include_pad=False)
        return (residual / (energy + (4 / 255) ** 2).sqrt()).tanh()

    def patch_features(self, views):
        baseline = super().patch_features(views)
        pixels = views.flatten(0, 1).float() / 255
        fine = self.directional_residual(pixels, 1)
        coarse = self.directional_residual(pixels, 3)
        return torch.cat((baseline[:, :6], fine, baseline[:, 9:12], coarse, baseline[:, 15:]), dim=1)


class StateFeature(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mixer = EfficientViMBlock(dim=width, mlp_ratio=2, state_dim=16)

    def forward(self, inputs):
        output, _ = self.mixer(inputs)
        return output


def build(arm, objective="patch_evidence", detail="chroma", backbone="delayed_stride"):
    if arm == "multiscale_residual":
        model = MultiscaleResidual(objective=objective, detail_family=detail, backbone=backbone)
        with torch.no_grad():
            model.features[0][0].weight[:, 6:9].zero_()
            model.features[0][0].weight[:, 12:15].zero_()
        return model
    model = wave.base.build("full", objective, detail, backbone)
    if arm == "spatial_state":
        with torch.random.fork_rng(devices=[]):
            model.features[5] = StateFeature(48)
            model.features[7] = StateFeature(64)
    return model


def check_design():
    torch.set_num_threads(2)
    data = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    for arm in METHODS:
        model = build(arm)
        logits = model(data)
        assert logits.shape == (2, 2) and torch.isfinite(logits).all()
        logits.square().sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if arm == "multiscale_residual":
            assert model.features[0][0].weight.grad[:, 6:9].abs().max() > 0


def main():
    old_plan = wave.plan

    def plan():
        record = old_plan()
        record["source_sha256"][str(PREVIOUS.relative_to(wave.runner.REPO))] = wave.core.digest(PREVIOUS)
        model_source = HERE.parent / "ssd" / "efficientvim.py"
        record["source_sha256"][str(model_source.relative_to(wave.runner.REPO))] = wave.core.digest(model_source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS=METHODS, MIXED_REPLACEMENT={},
                         build=build, plan=plan, check_initialization=check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
