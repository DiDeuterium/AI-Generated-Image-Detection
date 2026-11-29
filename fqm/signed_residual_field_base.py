"""Train a standalone image detector on signed native-pixel residuals."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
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
from spectral_field_base import EPOCHS, FieldBlock
from two_stage_texture_base import write_summary


MODEL = "signed_residual_field_base"
GRID_SIDE = 8
TILE = 32


def signed_kernels():
    kernels = []
    for step in (1, 2):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            kernel = torch.zeros(5, 5)
            kernel[2 - step * dy, 2 - step * dx] = -.5
            kernel[2, 2] = 1
            kernel[2 + step * dy, 2 + step * dx] = -.5
            kernels.append(kernel)
    return torch.stack(kernels).unsqueeze(1)


def signed_tiles(image):
    decoded = jpeg_roundtrip(image, quality=96, subsampling=2)
    luminance = np.asarray(pad_to_crop(decoded, TILE).convert("L"))
    height, width = luminance.shape
    y = np.rint(np.linspace(0, height - TILE, GRID_SIDE)).astype(int)
    x = np.rint(np.linspace(0, width - TILE, GRID_SIDE)).astype(int)
    tiles = np.lib.stride_tricks.sliding_window_view(luminance, (TILE, TILE))
    return tiles[y[:, None], x[None, :]]


class SignedResidualNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("kernels", signed_kernels(), persistent=False)
        self.local = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU(),
            FieldBlock(32, 1),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 48), nn.GELU(),
            FieldBlock(48, 1),
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
        )
        width = 128
        self.field = nn.Sequential(nn.Conv2d(128, width, 1),
                                   *(FieldBlock(width, dilation) for dilation in (1, 2, 1, 3, 1, 2)))
        self.attention = nn.Conv2d(width, 1, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width),
                                        nn.GELU(), nn.Dropout(.2), nn.Linear(width, 2))

    def phase_residuals(self, patches):
        scaled = (patches.float() - 128) / 8
        filtered = F.conv2d(F.pad(scaled, (2, 2, 2, 2), mode="reflect"), self.kernels)
        # Unshuffle carries each native lattice phase into its own channel.
        return F.pixel_unshuffle(filtered.float().asinh(), 2).contiguous(memory_format=torch.channels_last)

    def forward(self, pixels):
        patches = pixels.reshape(-1, 1, TILE, TILE)
        local = self.local(self.phase_residuals(patches))
        embeddings = torch.cat((local.mean(dim=(2, 3)), local.amax(dim=(2, 3))), dim=1)
        grid = embeddings.reshape(len(pixels), GRID_SIDE, GRID_SIDE, -1).permute(0, 3, 1, 2)
        cells = self.field(grid)
        weights = self.attention(cells).flatten(2).float().softmax(dim=-1)
        cells = cells.flatten(2).float()
        pooled = torch.cat((cells.mean(dim=-1), (cells * weights).sum(dim=-1)), dim=1)
        return self.classifier(pooled)


def signed_input(row, table, processing):
    with Image.open(row["path"]) as source:
        image = processing(source.convert("RGB"), row["image_id"])
    return (signed_tiles(image),)


def training_pair(sample, acquisitions):
    with Image.open(sample.path) as source:
        image = source.convert("RGB")
    return tuple((signed_tiles(view),) for view, _ in acquisitions(image, sample))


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
    model = SignedResidualNet().to(device, memory_format=torch.channels_last)
    report = {"variant": MODEL, "seed": SEED, "epochs": EPOCHS, "split_sha256": details["split_sha256"],
              "gpu": torch.cuda.get_device_name(device), "train_count": len(train),
              "calibration_count": len(calibration), "grid": GRID_SIDE, "native_window": TILE,
              "parameters": sum(p.numel() for p in model.parameters()),
              "treatment_counts_per_class": dict(acquisitions.counts)}
    write_summary(args.output, report, "training")
    print(json.dumps(report), flush=True)
    render = partial(training_pair, acquisitions=acquisitions)
    cached = cache_rendered_pairs(train, deadline, (((GRID_SIDE, GRID_SIDE, TILE, TILE), np.uint8),), render)
    labels = torch.tensor([row.label for row in train])
    fit(model, tuple(view[0] for view in cached), labels, args.output, device, EPOCHS, deadline,
        variant=MODEL, loss_fn=paired_loss)
    write_summary(args.output, report, "training_complete")


if __name__ == "__main__":
    main()
