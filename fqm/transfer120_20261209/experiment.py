"""Train a full-raster detector without resizing native test images."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
BASE = HERE.parent / "transfer80_20261208" / "experiment.py"
spec = importlib.util.spec_from_file_location("native_raster_training", BASE)
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)
core, runner, ablation = wave.core, wave.runner, wave.ablation
ARM = "whole_native_raster"
SCORER = "whole_native_image"
WIDTHS = (24, 40, 64, 96)


def whole_view(image, seed=None, count=4, *, grid_points=3, probe=None):
    assert probe is None
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    pixels = np.asarray(image)
    if seed is not None:
        rng = np.random.default_rng(seed)
        if rng.random() < .5:
            pixels = pixels[:, ::-1]
        if rng.random() < .5:
            pixels = pixels[::-1]
    return pixels.transpose(2, 0, 1)[None].copy()


def conv(in_width, out_width, stride):
    return nn.Sequential(nn.Conv2d(in_width, out_width, 3, padding=1, stride=stride, bias=False),
                         nn.BatchNorm2d(out_width), nn.GELU())


class RasterStage(nn.Module):
    def __init__(self, in_width, out_width):
        super().__init__()
        self.downsample = conv(in_width, out_width, 2)
        self.spatial = nn.Sequential(nn.Conv2d(out_width, out_width, 3, padding=1,
                                               groups=out_width, bias=False), nn.BatchNorm2d(out_width), nn.GELU(),
                                     nn.Conv2d(out_width, out_width, 1, bias=False), nn.BatchNorm2d(out_width))

    def forward(self, inputs):
        coarse = self.downsample(inputs)
        return F.gelu(coarse + self.spatial(coarse))


class WholeRaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv(24, 16, 1)
        channels = (16, *WIDTHS)
        self.stages = nn.ModuleList(RasterStage(a, b) for a, b in zip(channels, channels[1:]))
        self.positions = nn.Parameter(torch.zeros(1, 16 * 16, WIDTHS[-1]))
        self.context_norm = nn.LayerNorm(WIDTHS[-1])
        self.context = nn.MultiheadAttention(WIDTHS[-1], num_heads=4, batch_first=True)
        pooled_width = 2 * sum(WIDTHS)
        self.classifier = nn.Sequential(nn.LayerNorm(pooled_width), nn.Linear(pooled_width, 96),
                                        nn.GELU(), nn.Dropout(.15), nn.Linear(96, 2))

    def forward(self, views):
        assert views.shape[1:] == (1, 3, 512, 512)
        pixels = views[:, 0].float() / 255
        cells = F.pixel_unshuffle(pixels, 2).unflatten(1, (3, 4))
        low = cells.mean(dim=2)
        differences = (cells[:, :, 1:] - cells[:, :, :1]).flatten(1, 2)
        power = F.avg_pool2d(differences.square(), 5, stride=1, padding=2, count_include_pad=False)
        normalized = (differences / (power + (4 / 255) ** 2).sqrt()).tanh()
        residual = low - F.avg_pool2d(low, 3, stride=1, padding=1, count_include_pad=False)
        tensor = torch.cat((low - .5, 6 * differences, normalized, 6 * residual), dim=1)
        x = self.stem(tensor.contiguous(memory_format=torch.channels_last))
        summaries = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            tokens = x.flatten(2).transpose(1, 2)
            if index == len(self.stages) - 1:
                z = self.context_norm(tokens + self.positions)
                tokens = tokens + self.context(z, z, z, need_weights=False)[0]
            summaries.extend((tokens.mean(dim=1), tokens.std(dim=1, correction=0)))
        return self.classifier(torch.cat(summaries, dim=1))


def build(arm):
    assert arm == ARM
    return WholeRaster()


def scorer_scores(model, device, rows, profile, workers):
    score = runner.predict(model, rows, profile, device, workers)
    return {SCORER: score}


def lock_development(model, device, rows, arm, epoch, checkpoint, digest, workers):
    calibration = [r for r in rows if r["role"] == "calibrate"]
    scores = {p: runner.predict(model, calibration, p, device, workers) for p in ablation.CAL_PROFILES}
    thresholds, objective = core.calibrate_profiles([r["label"] for r in calibration], scores)
    lock = {"arm": arm, "epoch": epoch, "scorer": SCORER, "checkpoint": str(checkpoint.relative_to(PROTOCOL)),
            "checkpoint_sha256": core.digest(checkpoint), "config_sha256": digest,
            "threshold": thresholds["primary"], "calibration_objective": objective, "test_accessed": False}
    ablation.create_json(PROTOCOL / arm / "lock.json", lock)
    print(lock, flush=True)


def evaluate(arm, workers):
    lock_path = PROTOCOL / arm / "lock.json"
    lock = ablation.read_json(lock_path)
    assert not lock["test_accessed"] and lock["config_sha256"] == runner.config_digest()
    checkpoint = PROTOCOL / lock["checkpoint"]
    assert core.digest(checkpoint) == lock["checkpoint_sha256"]
    device = ablation.use_cuda()
    torch.set_num_threads(4)
    model = build(arm).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["weights"])

    def predict(rows):
        return runner.predict(model, rows, "native", device, workers)

    cutoff = lock["threshold"]
    report = ablation.development_report(ablation.development_rows(), predict, cutoff)
    ablation.create_json(PROTOCOL / arm / "test_evaluation_started.json", {"lock_sha256": core.digest(lock_path)})
    test = ablation.reference_rows()
    scores = predict(test)
    report.update({"arm": arm, "epoch": lock["epoch"], "scorer": SCORER,
                   "test": core.metrics([r["label"] for r in test], scores, cutoff),
                   "test_evaluation": "offline reference labels"})
    core.write_csv(PROTOCOL / arm / "test_scores.csv", [dict(image_id=r["image_id"], label=r["label"],
                                                            score=float(s))
                                                       for r, s in zip(test, scores, strict=True)])
    ablation.create_json(PROTOCOL / arm / "results.json", report)
    print(report["test"], flush=True)


def check_design():
    torch.set_num_threads(2)
    model = build(ARM)
    x = torch.randint(0, 256, (2, 1, 3, 512, 512), dtype=torch.uint8)
    assert whole_view(Image.new("RGB", (512, 512))).shape == (1, 3, 512, 512)
    scores = model(x)
    assert scores.shape == (2, 2) and scores.isfinite().all()
    F.cross_entropy(scores, torch.tensor([0, 1])).backward()
    assert model.context.in_proj_weight.grad.abs().max() > 0


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        core.patches = whole_view
        runner.scorer_scores = scorer_scores
        runner.lock_development = lock_development
        ablation.evaluate = evaluate

    def plan():
        record = original_plan()
        record["scorer"] = SCORER
        record["whole_image"] = {"input_side": 512, "initial_phase_pack": 2, "widths": list(WIDTHS),
                                 "attention_token_side": 16, "training_crop": "whole raster with random flips"}
        record["source_sha256"][str(BASE.relative_to(runner.REPO))] = hashlib.sha256(BASE.read_bytes()).hexdigest()
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=PROTOCOL,
                         ARMS={ARM: "native 512-pixel two-dimensional structure"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
