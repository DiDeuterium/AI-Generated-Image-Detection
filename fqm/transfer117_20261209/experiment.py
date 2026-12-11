"""Reduce within-label dependence on simple processing statistics."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "transfer80_20261208" / "experiment.py"
spec = importlib.util.spec_from_file_location("processing_dependence", BASE)
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)
ARM = "within_label_statistic_control"
PENALTY = .08
WARMUP_UPDATES = 1200
MODEL = None


@torch.no_grad()
def process_statistics(views):
    r, g, b = (views.float() / 255).unbind(dim=2)
    lum = .299 * r + .587 * g + .114 * b
    center = lum[..., 1:-1, 1:-1]
    laplace = (lum[..., :-2, 1:-1] + lum[..., 2:, 1:-1] +
               lum[..., 1:-1, :-2] + lum[..., 1:-1, 2:] - 4 * center)
    sharpness = (laplace.abs().mean(dim=(1, 2, 3)) + 1 / 255).log()
    axes = []
    for current in (lum, lum.transpose(-1, -2)):
        differences = current.diff(dim=-1)[..., :120].abs().unflatten(-1, (15, 8))
        phase = differences.mean(dim=(-2, -3))
        scale = phase.mean(dim=-1).clamp_min(1 / 255)
        parity = (phase[..., ::2].mean(dim=-1) - phase[..., 1::2].mean(dim=-1)).abs() / scale
        grid = phase.std(dim=-1, correction=0) / scale
        axes.append(torch.stack((parity.mean(dim=1), grid.mean(dim=1)), dim=1))
    return torch.cat((sharpness[:, None], (axes[0] + axes[1]) * .5), dim=1)


def within_label_dependence(logits, statistics, labels):
    margin = logits[:, 1] - logits[:, 0]
    components = []
    for label in (0, 1):
        features = statistics[labels == label]
        response = margin[labels == label]
        centered = features - features.mean(dim=0)
        response = response - response.mean()
        covariance = (response[:, None] * centered).mean(dim=0)
        variance = response.square().mean() * centered.square().mean(dim=0)
        components.append((covariance.square() / (variance + 1e-6)).mean())
    return torch.stack(components).mean()


class StatisticControlledTexture(wave.runner.PixelTexture):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.processing_statistics = None
        self.updates = 0

    def forward(self, views):
        self.processing_statistics = process_statistics(views) if self.training else None
        return super().forward(views)


def build(arm, objective="patch_evidence", detail="chroma", backbone="delayed_stride"):
    global MODEL
    assert arm == ARM
    MODEL = StatisticControlledTexture(objective=objective, detail_family=detail, backbone=backbone)
    return MODEL


def objective(logits, labels):
    values, MODEL.processing_statistics = MODEL.processing_statistics, None
    MODEL.updates += 1
    weight = PENALTY * min(1., MODEL.updates / WARMUP_UPDATES)
    return F.cross_entropy(logits, labels) + weight * within_label_dependence(logits, values, labels)


def check_design():
    torch.set_num_threads(2)
    model = build(ARM)
    x = torch.randint(0, 256, (4, 4, 3, 128, 128), dtype=torch.uint8)
    values = process_statistics(x)
    assert values.shape == (4, 3) and values.isfinite().all()
    labels = torch.tensor([0, 1, 0, 1])
    logits = model(x)
    assert within_label_dependence(logits, values, labels).isfinite()
    loss = objective(logits, labels)
    loss.backward()
    assert model.classifier[-1].weight.grad.isfinite().all()


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        wave.runner.F = SimpleNamespace(cross_entropy=objective)

    def plan():
        record = original_plan()
        record["dependence_penalty"] = {"max_weight": PENALTY, "warmup_updates": WARMUP_UPDATES,
                                        "statistics": ["sharpness", "column and row parity", "eight-pixel phase variation"],
                                        "aggregation": "mean squared within-label logit correlation"}
        record["source_sha256"][str(BASE.relative_to(wave.runner.REPO))] = wave.core.digest(BASE)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol",
                         ARMS={ARM: "mild direct penalty for dependence on three pixel statistics"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
