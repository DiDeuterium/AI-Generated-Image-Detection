"""A standalone detector that learns from a full-image field of local spectra."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.fft import rfft2
import torch
from torch import nn
from torch.nn import functional as F

from balanced_texture_acquisition import BalancedAcquisition
from detection.data import jpeg_roundtrip
from detection.training import seed_all
from lqy.codec_patch import labeled_data
from lqy.native import pad_to_crop
from lqy_resize_retrain import training_split
from native_texture_base import SEED, fit, paired_loss
from patch_evidence_texture import cache_rendered_pairs
from two_stage_texture_base import write_summary


MODEL = "spectral_field_base"
EPOCHS = 24
GRID_SIDE = 10
WINDOW = 32
COARSE_WINDOW = 2 * WINDOW
FREQUENCY_BINS = WINDOW * (WINDOW // 2 + 1)
LAGS = (1, 2, 3, 4, 6, 8)
CHANNELS = 2 * (FREQUENCY_BINS + 2 * len(LAGS))
TAPER = np.outer(np.hanning(WINDOW), np.hanning(WINDOW)).astype(np.float32)
TAPER_SUM = float(TAPER.sum())
TAPER_NORM = float(np.linalg.norm(TAPER))


def local_spectrum(patches):
    centered = patches - (patches * TAPER).sum(axis=(-2, -1), keepdims=True) / TAPER_SUM
    frequencies = rfft2(centered * TAPER, axes=(-2, -1)) / TAPER_NORM
    power = (frequencies.real ** 2 + frequencies.imag ** 2).reshape(GRID_SIDE, GRID_SIDE, FREQUENCY_BINS)
    # These correlations are invariant to translation inside a periodic pattern
    # and retain short-range resampling and grid cues alongside spectral energy.
    centered = patches - patches.mean(axis=(-2, -1), keepdims=True)
    normalization = np.mean(centered ** 2, axis=(-2, -1)) + 4
    correlations = []
    for lag in LAGS:
        correlations.extend((
            (centered[..., lag:] * centered[..., :-lag]).mean(axis=(-2, -1)) / normalization,
            (centered[..., lag:, :] * centered[..., :-lag, :]).mean(axis=(-2, -1)) / normalization,
        ))
    return np.concatenate((np.log1p(power), np.stack(correlations, axis=-1)), axis=-1)


def spectral_field(image):
    canonical = jpeg_roundtrip(image, quality=96, subsampling=2)
    luminance = np.asarray(pad_to_crop(canonical, COARSE_WINDOW).convert("L"), dtype=np.float32)
    height, width = luminance.shape
    y = np.rint(np.linspace(0, height - COARSE_WINDOW, GRID_SIDE)).astype(int)
    x = np.rint(np.linspace(0, width - COARSE_WINDOW, GRID_SIDE)).astype(int)
    large = np.lib.stride_tricks.sliding_window_view(luminance, (COARSE_WINDOW, COARSE_WINDOW))
    patches = large[y[:, None], x[None, :]]
    offset = (COARSE_WINDOW - WINDOW) // 2
    fine = patches[..., offset:offset + WINDOW, offset:offset + WINDOW]
    coarse = patches.reshape(GRID_SIDE, GRID_SIDE, WINDOW, 2, WINDOW, 2).mean(axis=(-3, -1))
    field = np.concatenate((local_spectrum(fine), local_spectrum(coarse)), axis=-1)
    return field.transpose(2, 0, 1).astype(np.float16, order="C")


class FieldBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.normalize = nn.GroupNorm(8, width)
        self.mix = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1))
        self.residual_scale = nn.Parameter(torch.full((1, width, 1, 1), .1))

    def forward(self, cells):
        update = self.mix(self.normalize(self.spatial(cells)))
        return cells + self.residual_scale.to(update.dtype) * update


class SpectralFieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        width = 128
        scale_channels = CHANNELS // 2
        self.frequency_projection = nn.Sequential(
            nn.Conv2d(CHANNELS, width, 1, groups=2, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.register_buffer("channel_gain", torch.ones((1, CHANNELS, 1, 1)), persistent=False)
        self.channel_gain[:, FREQUENCY_BINS:scale_channels] = 3
        self.channel_gain[:, scale_channels + FREQUENCY_BINS:] = 3
        self.field = nn.Sequential(nn.Conv2d(width, width, 1),
                                   *(FieldBlock(width, dilation) for dilation in (1, 2, 1, 3, 1, 2)))
        self.attention = nn.Conv2d(width, 1, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width),
                                        nn.GELU(), nn.Dropout(.2), nn.Linear(width, 2))

    def forward(self, pixels):
        projected = self.frequency_projection(pixels.float() * self.channel_gain)
        cells = self.field(projected).flatten(2)
        location_weights = self.attention(cells.unflatten(2, (GRID_SIDE, GRID_SIDE))).flatten(2).float().softmax(dim=-1)
        pooled = torch.cat((cells.float().mean(dim=-1), (cells.float() * location_weights).sum(dim=-1)), dim=1)
        return self.classifier(pooled)


def field_input(row, table, processing):
    with Image.open(row["path"]) as source:
        image = processing(source.convert("RGB"), row["image_id"])
    return (spectral_field(image),)


def training_pair(sample, acquisitions):
    with Image.open(sample.path) as source:
        image = source.convert("RGB")
    return tuple((spectral_field(view),) for view, _ in acquisitions(image, sample))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    deadline = time.monotonic() + 135 * 60
    split, details = labeled_data()
    train, calibration = training_split(split["train"])
    acquisitions = BalancedAcquisition(train)
    seed_all(SEED, device)
    model = SpectralFieldNet().to(device, memory_format=torch.channels_last)
    report = {"variant": MODEL, "seed": SEED, "epochs": EPOCHS, "split_sha256": details["split_sha256"],
              "gpu": torch.cuda.get_device_name(device), "train_count": len(train),
              "calibration_count": len(calibration), "grid": GRID_SIDE, "native_windows": [WINDOW, COARSE_WINDOW],
              "parameters": sum(p.numel() for p in model.parameters()),
              "treatment_counts_per_class": dict(acquisitions.counts)}
    write_summary(args.output, report, "training")
    print(json.dumps(report), flush=True)
    render = partial(training_pair, acquisitions=acquisitions)
    views = cache_rendered_pairs(train, deadline, (((CHANNELS, GRID_SIDE, GRID_SIDE), np.float16),), render)
    labels = torch.tensor([row.label for row in train])
    fit(model, tuple(view[0] for view in views), labels, args.output, device, EPOCHS, deadline,
        variant=MODEL, loss_fn=paired_loss)
    write_summary(args.output, report, "training_complete")


if __name__ == "__main__":
    main()
