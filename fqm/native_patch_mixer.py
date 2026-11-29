"""Compare attention and convolution on the same native JPEG-response tiles."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from detection.training import seed_all
from lqy.codec_patch import labeled_data, tables_by_frequency
from lqy.jpeg_history import jpeg_profile
from lqy.source_holdout import source_folds
from lqy_resize_retrain import training_split
from native_texture_base import SEED, fit
from patch_evidence_texture import PATCH_COUNT, GridTexture, grid_supervision
from self_supervised_texture_base import texture_batch
from spatial_spectrum_texture import EPOCHS, cache_spatial_views
from two_stage_texture_base import write_summary


TRANSFORMER_MODEL = "native_patch_transformer"
CONV_MODEL = "native_patch_mixer_cnn"
MODELS = (TRANSFORMER_MODEL, CONV_MODEL)
WIDTH = 64
HEADS = 4
SOURCE_EPOCHS = 12


class RelativeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.bias = nn.Parameter(torch.zeros(HEADS, 25))
        slots = torch.arange(PATCH_COUNT)
        coordinates = torch.stack((slots // 3, slots % 3), dim=-1)
        offset = coordinates[:, None] - coordinates[None, :] + 2
        self.register_buffer("relative_index", 5 * offset[..., 0] + offset[..., 1], persistent=False)

    def forward(self, tokens, valid):
        batch = len(tokens)
        query, key, value = self.qkv(tokens).reshape(batch, PATCH_COUNT, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        attention = (query @ key.transpose(-2, -1)).float() * ((WIDTH // HEADS) ** -.5)
        attention = attention + self.bias[:, self.relative_index]
        attention = attention.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(dim=-1)
        mixed = (attention.to(value.dtype) @ value).transpose(1, 2).reshape(batch, PATCH_COUNT, WIDTH)
        return self.output(mixed)


class ConvolutionMixer(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.spatial = nn.Conv2d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation, groups=2)

    def forward(self, tokens, valid):
        field = tokens.masked_fill(~valid[..., None], 0).transpose(1, 2).unflatten(-1, (3, 3))
        return self.spatial(field.contiguous(memory_format=torch.channels_last)).flatten(2).transpose(1, 2)


class MixerBlock(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.mixer = mixer
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, tokens, valid):
        tokens = tokens + self.mixer(self.norm1(tokens), valid)
        return tokens + self.ffn(self.norm2(tokens))


class PatchMixerTexture(GridTexture):
    def __init__(self, *, transformer):
        super().__init__()
        backbone_width = self.attention.in_features
        self.projection_to_tokens = nn.Sequential(nn.LayerNorm(backbone_width), nn.Linear(backbone_width, WIDTH))
        self.positions = nn.Parameter(torch.zeros(1, PATCH_COUNT, WIDTH))
        self.mixers = nn.ModuleList(
            MixerBlock(RelativeAttention() if transformer else ConvolutionMixer(dilation))
            for dilation in (1, 2, 1)
        )
        self.attention = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        self.classifier = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH),
                                        nn.GELU(), nn.Dropout(.15), nn.Linear(WIDTH, 2))

    def classify_mixed(self, patches, valid, anchors):
        tokens = self.projection_to_tokens(patches) + self.positions
        for block in self.mixers:
            tokens = block(tokens, valid)
        pooled = torch.cat((self.pool_valid(tokens, anchors), self.pool_valid(tokens, valid)), dim=1)
        return self.classifier(pooled)

    def forward(self, pixels, overlap, anchors):
        valid = overlap.diagonal(dim1=1, dim2=2) > 0
        return self.classify_mixed(self.valid_embeddings(pixels, valid), valid, anchors)


def model_for(variant):
    if variant not in MODELS:
        raise ValueError(f"Unknown patch mixer: {variant}")
    return PatchMixerTexture(transformer=variant == TRANSFORMER_MODEL)


def mixer_loss(model, first, second, labels):
    pixels, overlap, targets, active, anchors, _ = (torch.cat((a, b)) for a, b in zip(first, second, strict=True))
    valid = overlap.diagonal(dim1=1, dim2=2) > 0
    patches = model.valid_embeddings(pixels, valid)
    return grid_supervision(model, patches, valid, targets, active, model.classify_mixed(patches, valid, anchors), labels)


def source_groups(samples, labels, sizes, official_end, fit_ids):
    for name, (eligible, _, heldout) in source_folds(samples, labels, sizes, official_end).items():
        train = [[i for i in eligible.tolist() if i in fit_ids and samples[i].label == y] for y in (0, 1)]
        per_class = min(map(len, train))
        anchor_count = min(160, per_class // 10)
        if not anchor_count:
            raise ValueError(f"Not enough examples for source split {name}")
        fit_rows = [samples[i] for group in train for i in group[:per_class - anchor_count]]
        anchors = [samples[i] for group in train for i in group[per_class - anchor_count:per_class]]
        yield name, fit_rows, anchors, [samples[i] for i in heldout.tolist()]


def source_codec_table(rows):
    profiles = (jpeg_profile(row) for row in rows if row.label == 0)
    counts = Counter(profile[1:] for profile in profiles if profile is not None)
    if not counts:
        raise ValueError("No JPEG quantization table in source training rows")
    return counts.most_common(1)[0][0]


def train_one(output, variant, train, anchors, table, split_hash, epochs, device, deadline, *,
              cache_views=cache_spatial_views, source_replacements=None, sample_order=None):
    output.mkdir(parents=True, exist_ok=False)
    seed_all(SEED, device)
    model = model_for(variant).to(device, memory_format=torch.channels_last)
    report = {"variant": variant, "seed": SEED, "epochs": epochs, "split_sha256": split_hash,
              "gpu": torch.cuda.get_device_name(device), "train_count": len(train),
              "calibration_count": len(anchors), "codec_table": table,
              "parameters": sum(p.numel() for p in model.parameters())}
    if source_replacements is not None:
        report["source_replacements"] = source_replacements
    if sample_order is not None:
        report["size_sampling"] = sample_order.summary()
    write_summary(output, report, "training")
    print(f"{output}: {json.dumps(report)}", flush=True)
    views = cache_views(train, table, deadline)
    labels = torch.tensor([row.label for row in train])
    fit(model, views, labels, output, device, epochs, deadline,
        variant=variant, get_batch=texture_batch, loss_fn=mixer_loss, sample_order=sample_order)
    write_summary(output, report, "training_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=MODELS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    deadline = time.monotonic() + 135 * 60
    split, details = labeled_data()
    train, anchors = training_split(split["train"])
    table = tables_by_frequency(split["train"])[0][0]
    train_one(args.output, args.variant, train, anchors, table, details["split_sha256"], EPOCHS, device, deadline)

    from lqy.codec_anchor import prepare_data

    samples, labels, sizes, _, _, full, _, split_hash = prepare_data()
    if split_hash != details["split_sha256"]:
        raise ValueError("Unexpected source split identity")
    train_ids = {row.image_id for row in train}
    fit_ids = {i for i in full.tolist() if samples[i].image_id in train_ids}
    for name, source_train, source_anchors, _ in source_groups(samples, labels, sizes, len(full), fit_ids):
        source_table = source_codec_table(source_train)
        train_one(args.output / name, args.variant, source_train, source_anchors, source_table,
                  split_hash, SOURCE_EPOCHS, device, deadline)


if __name__ == "__main__":
    main()
