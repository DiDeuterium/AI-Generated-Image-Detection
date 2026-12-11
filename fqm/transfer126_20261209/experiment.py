"""Test a longer native-resolution residual stem before spatial pooling."""

import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "transfer80_20261208" / "experiment.py"
spec = importlib.util.spec_from_file_location("expanded_native_residual_training", BASE)
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)
ARM = "expanded_native_residual"
RESIDUAL_DEPTH = 5
WIDTHS = (16, 24, 32, 48, 64)


def convolution(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels))


class PooledResidual(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(convolution(in_channels, out_channels), nn.ReLU(),
                                  convolution(out_channels, out_channels), nn.AvgPool2d(2))
        self.shortcut = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                      nn.BatchNorm2d(out_channels))

    def forward(self, features):
        return F.relu(self.main(features) + self.shortcut(features))


class ResidualTexture(wave.runner.PixelTexture):
    def __init__(self):
        super().__init__(objective="patch_evidence", detail_family="chroma", backbone="delayed_stride")
        native_width = WIDTHS[0]
        residual = type(self.features[1])
        layers = [convolution(24, native_width), nn.ReLU()]
        layers.extend(residual(native_width) for _ in range(RESIDUAL_DEPTH))
        layers.extend(PooledResidual(a, b) for a, b in zip(WIDTHS, WIDTHS[1:]))
        self.features = nn.Sequential(*layers)


def build(arm):
    assert arm == ARM
    return ResidualTexture()


def check_design():
    torch.set_num_threads(2)
    model = build(ARM)
    x = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    with torch.no_grad():
        encoded = model.patch_features(x)
        assert model.features[:2 + RESIDUAL_DEPTH](encoded).shape == (8, WIDTHS[0], 128, 128)
        assert model.features(encoded).shape == (8, WIDTHS[-1], 8, 8)
    logits = model(x)
    assert logits.shape == (2, 2) and logits.isfinite().all()
    F.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert model.features[0][0].weight.grad.abs().max() > 0


def main():
    original_plan = wave.plan

    def plan():
        record = original_plan()
        record["residual_stem"] = {"full_resolution_blocks": RESIDUAL_DEPTH, "widths": list(WIDTHS),
                                   "reduction": "successive average pooling after the native stem",
                                   "reference": "https://ieeexplore.ieee.org/abstract/document/8470101"}
        record["source_sha256"][str(BASE.relative_to(wave.runner.REPO))] = wave.core.digest(BASE)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS={ARM: "deeper native-scale residual stem"},
                         MIXED_REPLACEMENT={}, plan=plan, build=build,
                         check_initialization=check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
