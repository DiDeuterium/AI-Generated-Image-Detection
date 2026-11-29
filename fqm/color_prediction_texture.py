"""Train a native-scale CNN with masked color or luminance prediction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from detection.data import jpeg_roundtrip
from detection.training import seed_all
from lqy.canonical_augmentation import CANONICAL
from lqy.codec_patch import labeled_data
from lqy.native import pad_to_crop
from lqy.night_train import CROP, check_time
from lqy_resize_retrain import training_split
from native_texture_base import SEED, consistency_loss, fit
from patch_evidence_texture import PATCH_COUNT, grid_layout, native_acquisitions
from self_supervised_texture_base import AUXILIARY_WEIGHT, texture_batch
from two_stage_texture_base import write_summary


COLOR_MODEL = "masked_chroma_texture"
GRAY_MODEL = "masked_luminance_texture"
MODELS = (COLOR_MODEL, GRAY_MODEL)
EPOCHS = 24


def haar_differences(cells):
    top_left, top_right, bottom_left, bottom_right = cells.unbind(2)
    horizontal = (top_right - top_left + bottom_right - bottom_left) * .5
    vertical = (bottom_left - top_left + bottom_right - top_right) * .5
    diagonal = (top_left - top_right - bottom_left + bottom_right) * .5
    return torch.stack((horizontal, vertical, diagonal), dim=2).flatten(1, 2)


def cell_coefficients(planes):
    # Each coefficient sees only its own 4x4 cell. A visible coefficient cannot
    # contain any pixel from a neighboring masked cell.
    batch, channels, height, width = planes.shape
    fine = F.pixel_unshuffle(planes, 2).reshape(batch, channels, 4, height // 2, width // 2)
    coarse = F.pixel_unshuffle(fine.mean(dim=2), 2).reshape(batch, channels, 4, height // 4, width // 4)
    bands = haar_differences(fine)
    energy = F.avg_pool2d(bands.square(), 2).mul(24 ** 2).log1p()
    signed_fine = (24 * F.avg_pool2d(bands, 2)).asinh()
    signed_coarse = (24 * haar_differences(coarse)).asinh()
    return energy, signed_fine, signed_coarse


class SpatialBlock(nn.Sequential):
    def __init__(self, in_width, out_width, *, stride=1):
        super().__init__(
            nn.Conv2d(in_width, in_width, 3, stride=stride, padding=1, groups=in_width, bias=False),
            nn.Conv2d(in_width, out_width, 1, bias=False),
            nn.BatchNorm2d(out_width),
            nn.GELU(),
        )


class MaskedTexture(nn.Module):
    def __init__(self, *, color=True):
        super().__init__()
        self.color = color
        cells = torch.arange(CROP // 4) // 2
        self.register_buffer("hidden", ((cells[:, None] + cells[None, :]) % 2 == 0)[None, None])
        self.stem = nn.Sequential(nn.Conv2d(16, 40, 3, padding=1, bias=False), nn.BatchNorm2d(40), nn.GELU(),
                                  SpatialBlock(40, 48), SpatialBlock(48, 48))
        self.predictor = nn.Conv2d(48, 6, 1)
        self.backbone = nn.Sequential(SpatialBlock(48, 64, stride=2), SpatialBlock(64, 96, stride=2),
                                      SpatialBlock(96, 96, stride=2))
        self.attention = nn.Linear(192, 1)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        self.classifier = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96),
                                        nn.GELU(), nn.Dropout(.15), nn.Linear(96, 2))

    def masked_features(self, pixels):
        r, g, b = (pixels.float() / 255).split(1, dim=1)
        luminance = .299 * r + .587 * g + .114 * b
        # Both arms run the same operations at the same widths. Only the color
        # arm can observe opponent-channel information.
        detail = torch.cat((.564 * (b - luminance), .713 * (r - luminance)), dim=1) if self.color else (
            luminance.expand(-1, 2, -1, -1)
        )
        energy, fine, coarse = cell_coefficients(torch.cat((luminance, detail), dim=1))
        target = energy[:, 3:] if self.color else torch.cat((energy[:, :3], fine[:, :3]), dim=1)
        visible = torch.cat((energy[:, 3:], fine[:, 3:]), dim=1)
        mask = self.hidden.expand(len(pixels), -1, -1, -1)
        inputs = torch.cat((coarse[:, :3], visible.masked_fill(mask, 0), mask), dim=1)
        return inputs.contiguous(memory_format=torch.channels_last), target

    def outputs(self, pixels, valid, *, predict=False):
        features, target = self.masked_features(pixels[valid])
        spatial = self.stem(features)
        encoded = self.backbone(spatial)
        embedding = torch.cat((encoded.mean(dim=(2, 3)), encoded.amax(dim=(2, 3))), dim=1)
        patches = embedding.new_zeros((*valid.shape, embedding.shape[-1]))
        patches = patches.masked_scatter(valid[..., None], embedding.flatten())
        weights = self.attention(patches).float().squeeze(-1).masked_fill(~valid, -torch.inf).softmax(dim=1)
        mean = patches.float().sum(dim=1) / valid.sum(dim=1, keepdim=True)
        pooled = .5 * (mean + (patches * weights[..., None]).sum(dim=1))
        logits = self.classifier(pooled)
        if not predict:
            return logits
        error = F.smooth_l1_loss(self.predictor(spatial).float(), target, reduction="none")
        return logits, error.masked_select(self.hidden).mean()

    def forward(self, pixels, valid):
        return self.outputs(pixels, valid)


def render_patches(image):
    offsets, _ = grid_layout(image.size)
    canonical = jpeg_roundtrip(image, quality=CANONICAL, subsampling=2)
    rgb = np.asarray(pad_to_crop(canonical, CROP))
    pixels = np.zeros((PATCH_COUNT, 3, CROP, CROP), dtype=np.uint8)
    for index, (left, top) in enumerate(offsets):
        pixels[index] = rgb[top:top + CROP, left:left + CROP].transpose(2, 0, 1)
    return pixels, np.arange(PATCH_COUNT) < len(offsets)


def masked_input(row, table, processing):
    with Image.open(row["path"]) as source:
        image = processing(source.convert("RGB"), row["image_id"])
    return render_patches(image)


def training_pair(sample):
    with Image.open(sample.path) as source:
        image = source.convert("RGB")
    return tuple(render_patches(view) for view, _ in native_acquisitions(image, sample))


def cache_views(samples, deadline):
    views = [(np.empty((len(samples), PATCH_COUNT, 3, CROP, CROP), np.uint8),
              np.empty((len(samples), PATCH_COUNT), bool)) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for start in range(0, len(samples), 32):
            check_time(deadline)
            for index, pair in enumerate(workers.map(training_pair, samples[start:start + 32]), start=start):
                for (pixels, valid), (patches, mask) in zip(views, pair, strict=True):
                    pixels[index], valid[index] = patches, mask
            if (start + 32) % 640 == 0 or start + 32 >= len(samples):
                print(f"Cached {min(start + 32, len(samples))}/{len(samples)} images", flush=True)
    return tuple(tuple(map(torch.from_numpy, view)) for view in views)


def masked_loss(model, first, second, labels):
    pixels, valid = (torch.cat((a, b)) for a, b in zip(first, second, strict=True))
    logits, auxiliary = model.outputs(pixels, valid, predict=True)
    return consistency_loss(*logits.float().chunk(2), labels) + AUXILIARY_WEIGHT * auxiliary


def model_for(variant):
    if variant not in MODELS:
        raise ValueError(f"Unknown masked texture model: {variant}")
    return MaskedTexture(color=variant == COLOR_MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=MODELS, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    deadline = time.monotonic() + 135 * 60
    split, details = labeled_data()
    train, calibration = training_split(split["train"])
    seed_all(SEED, device)
    model = model_for(args.variant).to(device, memory_format=torch.channels_last)
    report = {"variant": args.variant, "seed": SEED, "epochs": EPOCHS, "split_sha256": details["split_sha256"],
              "gpu": torch.cuda.get_device_name(device), "train_count": len(train),
              "calibration_count": len(calibration), "max_patches": PATCH_COUNT,
              "auxiliary_weight": AUXILIARY_WEIGHT, "parameters": sum(p.numel() for p in model.parameters())}
    write_summary(args.output, report, "training")
    print(json.dumps(report), flush=True)
    views = cache_views(train, deadline)
    labels = torch.tensor([row.label for row in train])
    fit(model, views, labels, args.output, device, EPOCHS, deadline,
        variant=args.variant, get_batch=texture_batch, loss_fn=masked_loss)
    write_summary(args.output, report, "training_complete")


if __name__ == "__main__":
    main()
