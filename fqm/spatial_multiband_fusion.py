"""Jointly learn feature fusion over the spatial and multiband texture encoders."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn

from detection.training import seed_all
from lqy.codec_patch import labeled_data, tables_by_frequency
from lqy_resize_retrain import training_split
from native_texture_base import SEED, consistency_loss, fit
from patch_evidence_texture import MultibandAnchorTexture, grid_supervision
from self_supervised_texture_base import texture_batch
from spatial_spectrum_texture import EPOCHS, SPECTRUM_WEIGHT, SpatialSpectrumTexture, cache_spatial_views
from two_stage_texture_base import write_summary


MODEL = "spatial_multiband_fusion"
BRANCH_WEIGHT = .25


class TextureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = SpatialSpectrumTexture()
        self.multiband = MultibandAnchorTexture()
        patch_width = self.spatial.attention.in_features
        spatial_width = self.spatial.spatial_margin.in_features
        width = 96
        self.spatial_projection = nn.Sequential(nn.LayerNorm(2 * patch_width + spatial_width),
                                                nn.Linear(2 * patch_width + spatial_width, width), nn.GELU())
        self.multiband_projection = nn.Sequential(nn.LayerNorm(2 * patch_width),
                                                  nn.Linear(2 * patch_width, width), nn.GELU())
        self.classifier = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width),
                                        nn.GELU(), nn.Dropout(.15), nn.Linear(width, 2))

    def outputs(self, pixels, overlap, anchors, *, auxiliary=False):
        valid = overlap.diagonal(dim1=1, dim2=2) > 0
        spatial = self.spatial.valid_embeddings(pixels, valid)
        bands = self.multiband.valid_embeddings(pixels, valid)
        tokens = self.spatial.spatial_embedding(spatial)
        geometry = self.spatial.spatial_summary(tokens, valid)
        spatial_features = torch.cat((self.spatial.pool_valid(spatial, anchors),
                                      self.spatial.pool_valid(spatial, valid), geometry), dim=1)
        band_features = torch.cat((self.multiband.pool_valid(bands, anchors),
                                   self.multiband.pool_valid(bands, valid)), dim=1)
        fused = torch.cat((self.spatial_projection(spatial_features),
                           self.multiband_projection(band_features)), dim=1)
        logits = self.classifier(fused)
        if not auxiliary:
            return logits
        spatial_logits, spatial_anchor = self.spatial.classify_with_context(spatial, overlap, valid, anchors)
        spatial_logits = self.spatial.add_spatial_margin(spatial_logits, geometry, valid)
        band_logits, band_anchor = self.multiband.classify_with_context(bands, overlap, valid, anchors)
        return logits, valid, tokens, ((spatial, spatial_logits, spatial_anchor), (bands, band_logits, band_anchor))

    def forward(self, pixels, overlap, anchors):
        return self.outputs(pixels, overlap, anchors)


def fusion_loss(model, first, second, labels):
    pixels, overlap, targets, active, anchors, spectrum = (torch.cat((a, b)) for a, b in zip(first, second, strict=True))
    logits, valid, tokens, branches = model.outputs(pixels, overlap, anchors, auxiliary=True)
    fused_loss = consistency_loss(*logits.float().chunk(2), labels)
    branch_loss = sum(
        grid_supervision(encoder, embeddings, valid, targets, active, predictions, labels, anchor_predictions)
        for encoder, (embeddings, predictions, anchor_predictions)
        in zip((model.spatial, model.multiband), branches, strict=True)
    ) / len(branches)
    spectral_loss = model.spatial.spectrum_loss(tokens, overlap, valid, spectrum)
    return fused_loss + BRANCH_WEIGHT * (branch_loss + SPECTRUM_WEIGHT * spectral_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    deadline = time.monotonic() + 135 * 60
    split, details = labeled_data()
    train, calibration = training_split(split["train"])
    table = tables_by_frequency(split["train"])[0][0]
    seed_all(SEED, device)
    model = TextureFusion().to(device, memory_format=torch.channels_last)
    report = {"variant": MODEL, "seed": SEED, "epochs": EPOCHS, "split_sha256": details["split_sha256"],
              "gpu": torch.cuda.get_device_name(device), "train_count": len(train),
              "calibration_count": len(calibration), "branch_loss_weight": BRANCH_WEIGHT,
              "ema_decay": args.ema_decay,
              "parameters": sum(p.numel() for p in model.parameters())}
    write_summary(args.output, report, "training")
    print(json.dumps(report), flush=True)
    views = cache_spatial_views(train, table, deadline)
    labels = torch.tensor([row.label for row in train])
    fit(model, views, labels, args.output, device, EPOCHS, deadline,
        variant=MODEL, get_batch=texture_batch, loss_fn=fusion_loss, ema_decay=args.ema_decay)
    write_summary(args.output, report, "training_complete")


if __name__ == "__main__":
    main()
