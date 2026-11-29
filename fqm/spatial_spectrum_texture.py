"""Train a native-scale detector with spatially organized patch spectra."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from detection.training import seed_all
from lqy.codec_patch import labeled_data, tables_by_frequency
from lqy.night_train import CROP
from lqy_resize_retrain import training_split
from native_texture_base import SEED, fit
from patch_evidence_texture import (
    PATCH_COUNT, AnchorContextTexture, anchor_roles, cache_rendered_pairs,
    grid_layout, grid_supervision, grid_targets, native_acquisitions, render_grid,
)
from self_supervised_texture_base import TARGET_COUNT, texture_batch
from two_stage_texture_base import write_summary


SPATIAL_MODEL = "spatial_spectrum_texture"
SHUFFLED_MODEL = "shuffled_spectrum_texture"
MODELS = (SPATIAL_MODEL, SHUFFLED_MODEL)
SPECTRUM_BANDS = 3
SPECTRUM_WEIGHT = .1
MAX_OVERLAP = .25
EPOCHS = 24


class SpatialSpectrumTexture(AnchorContextTexture):
    def __init__(self):
        super().__init__()
        width = 48
        self.spatial_embedding = nn.Linear(self.attention.in_features, width)
        self.near = nn.Conv2d(width + 1, width, 3, padding=1)
        self.far = nn.Conv2d(width, width, 3, padding=2, dilation=2)
        self.spectrum = nn.Linear(width, SPECTRUM_BANDS)
        self.spatial_margin = nn.Linear(width, 1)
        nn.init.zeros_(self.spatial_margin.weight)
        nn.init.zeros_(self.spatial_margin.bias)

    def spatial_features(self, tokens, visible):
        # A visibility plane distinguishes missing locations from zero features.
        grid = torch.cat((tokens.masked_fill(~visible[..., None], 0), visible[..., None]), dim=-1)
        grid = grid.unflatten(-2, (3, 3)).movedim(-1, -3).flatten(0, -4)
        near = F.gelu(self.near(grid))
        features = near + F.gelu(self.far(near))
        return features.flatten(2).transpose(1, 2)

    def classify_spatial(self, patches, overlap, valid, anchors):
        logits, anchor_logits = self.classify_with_context(patches, overlap, valid, anchors)
        tokens = self.spatial_embedding(patches)
        pooled = self.spatial_summary(tokens, valid)
        return self.add_spatial_margin(logits, pooled, valid), anchor_logits, tokens

    def spatial_summary(self, tokens, valid):
        context = self.spatial_features(tokens, valid)
        return context.masked_fill(~valid[..., None], 0).sum(dim=1) / valid.sum(dim=1, keepdim=True)

    def add_spatial_margin(self, logits, pooled, valid):
        margin = self.spatial_margin(pooled).float().tanh() * (valid.sum(dim=1, keepdim=True) > 1)
        return logits + torch.cat((-margin, margin), dim=1)

    def spectrum_loss(self, tokens, overlap, valid, targets):
        visible = (overlap <= MAX_OVERLAP) & valid[:, None, :]
        # Each prediction gets its own input grid with the target and heavily
        # overlapping crops hidden. Invalid slots never contribute to the loss.
        grids = self.spatial_features(tokens[:, None].expand(-1, PATCH_COUNT, -1, -1), visible)
        predictions = self.spectrum(grids.reshape(-1, PATCH_COUNT, PATCH_COUNT, grids.shape[-1])
                                    .diagonal(dim1=1, dim2=2).transpose(1, 2))
        active = visible.any(dim=-1) & valid
        errors = F.smooth_l1_loss(predictions.float(), targets, reduction="none").mean(dim=-1)
        return (errors * active).sum() / active.sum().clamp_min(1)

    def forward(self, pixels, overlap, anchors):
        valid = overlap.diagonal(dim1=1, dim2=2) > 0
        patches = self.valid_embeddings(pixels, valid)
        return self.classify_spatial(patches, overlap, valid, anchors)[0]


def grid_positions(size, image_id, *, shuffle):
    offsets, boxes = grid_layout(size)
    width, height = (max(0, axis - CROP) for axis in size)
    slots = np.array([(round(2 * x / width) if width else 1) +
                      3 * (round(2 * y / height) if height else 1) for x, y in offsets])
    if shuffle:
        seed = int.from_bytes(sha256(f"shuffle-grid:{image_id}".encode()).digest()[:8], "big")
        # Missing locations, the covered pixels and the patch identities stay fixed.
        slots = np.random.default_rng(seed).permutation(slots)
    return slots, boxes


def scatter_patches(values, slots):
    result = np.zeros_like(values)
    result[slots] = values[:len(slots)]
    return result


def spatial_grid(image, image_id, table, *, shuffle):
    slots, _ = grid_positions(image.size, image_id, shuffle=shuffle)
    pixels, overlap, boxes = render_grid(image, table)
    arranged = np.zeros_like(overlap)
    arranged[np.ix_(slots, slots)] = overlap[:len(slots), :len(slots)]
    anchors = scatter_patches(anchor_roles(image.size), slots)
    return scatter_patches(pixels, slots), arranged, anchors, boxes, slots


def spatial_input(row, table, processing, *, shuffle=False):
    with Image.open(row["path"]) as source:
        image = processing(source.convert("RGB"), row["image_id"])
    return spatial_grid(image, row["image_id"], table, shuffle=shuffle)[:3]


def original_spectrum(image, rendered_size, boxes):
    width, height = rendered_size
    result = np.zeros((PATCH_COUNT, SPECTRUM_BANDS), dtype=np.float32)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        left, right = x0 * image.shape[1] // width, (x1 * image.shape[1] + width - 1) // width
        top, bottom = y0 * image.shape[0] // height, (y1 * image.shape[0] + height - 1) // height
        crop = image[top:bottom, left:right]
        rows, cols = crop.shape
        crop = np.pad(crop, ((0, max(0, 4 - rows)), (0, max(0, 4 - cols))), mode="edge")
        rows, cols = (axis // 2 for axis in crop.shape)
        coarse = crop[:2 * rows, :2 * cols].reshape(rows, 2, cols, 2).mean(axis=(1, 3))
        a, b = coarse[:-1, :-1], coarse[:-1, 1:]
        c, d = coarse[1:, :-1], coarse[1:, 1:]
        for band, response in enumerate((b + d - a - c, c + d - a - b, a + d - b - c)):
            result[index, band] = np.log1p(np.sqrt(np.mean(response ** 2)) / 8)
    return result


def training_pair(sample, table, *, shuffle, acquisitions=native_acquisitions):
    with Image.open(sample.path) as source:
        image = source.convert("RGB")
    luma = np.asarray(image.convert("L"), dtype=np.float32)
    for processed, active in acquisitions(image, sample):
        pixels, overlap, anchors, boxes, slots = spatial_grid(processed, sample.image_id, table, shuffle=shuffle)
        texture = (grid_targets(image, processed.size, boxes) if active
                   else np.zeros((PATCH_COUNT, TARGET_COUNT), dtype=np.float32))
        spectrum = original_spectrum(luma, processed.size, boxes)
        yield pixels, overlap, scatter_patches(texture, slots), active, anchors, scatter_patches(spectrum, slots)


def training_loss(model, first, second, labels):
    pixels, overlap, texture, active, anchors, spectra = (torch.cat((a, b)) for a, b in zip(first, second, strict=True))
    valid = overlap.diagonal(dim1=1, dim2=2) > 0
    patches = model.valid_embeddings(pixels, valid)
    logits, anchor_logits, tokens = model.classify_spatial(patches, overlap, valid, anchors)
    supervised = grid_supervision(model, patches, valid, texture, active, logits, labels, anchor_logits)
    return supervised + SPECTRUM_WEIGHT * model.spectrum_loss(tokens, overlap, valid, spectra)


def cache_spatial_views(samples, table, deadline, *, shuffle=False, acquisitions=native_acquisitions):
    fields = (
        ((PATCH_COUNT, 6, CROP, CROP), np.uint8), ((PATCH_COUNT, PATCH_COUNT), np.float32),
        ((PATCH_COUNT, TARGET_COUNT), np.float32), ((), bool), ((PATCH_COUNT,), bool),
        ((PATCH_COUNT, SPECTRUM_BANDS), np.float32),
    )
    render = partial(training_pair, table=table, shuffle=shuffle, acquisitions=acquisitions)
    return cache_rendered_pairs(samples, deadline, fields, render)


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
    table = tables_by_frequency(split["train"])[0][0]
    seed_all(SEED, device)
    model = SpatialSpectrumTexture().to(device, memory_format=torch.channels_last)
    shuffle = args.variant == SHUFFLED_MODEL
    report = {"variant": args.variant, "shuffle_coordinates": shuffle, "seed": SEED, "epochs": EPOCHS,
              "split_sha256": details["split_sha256"], "gpu": torch.cuda.get_device_name(device),
              "train_count": len(train), "calibration_count": len(calibration), "max_patches": PATCH_COUNT,
              "spectrum_weight": SPECTRUM_WEIGHT, "maximum_prediction_overlap": MAX_OVERLAP,
              "parameters": sum(p.numel() for p in model.parameters())}
    write_summary(args.output, report, "training")
    print(json.dumps(report), flush=True)
    views = cache_spatial_views(train, table, deadline, shuffle=shuffle)
    labels = torch.tensor([row.label for row in train])
    fit(model, views, labels, args.output, device, EPOCHS, deadline,
        variant=args.variant, get_batch=texture_batch, loss_fn=training_loss)
    write_summary(args.output, report, "training_complete")


if __name__ == "__main__":
    main()
