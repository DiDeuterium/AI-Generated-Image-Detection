"""Test the effect of exposing a fixed-size CNN to 1024-pixel generated images."""
import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
import time

import torch

from lqy.codec_anchor import prepare_data
from lqy_replay import read_json
from lqy_resize_retrain import training_split
from native_patch_mixer import CONV_MODEL, SOURCE_EPOCHS, source_codec_table, source_groups, train_one
from patch_evidence_texture import native_acquisitions
from spatial_spectrum_texture import cache_spatial_views


FOLD = "native_1024"
SWAPS = 185


def source_replacement(samples, sizes, eligible, original, calibration):
    dimensions = {row.image_id: size for row, size in zip(samples, sizes, strict=True)}
    used = {row.image_id for row in (*original, *calibration)}

    def sort_key(row):
        return sha256(f"native-1024-exposure:{row.image_id}".encode()).digest()

    donors = sorted((row for row in original if row.label == 1 and dimensions[row.image_id] == (512, 512)),
                    key=sort_key)
    replacements = sorted((row for row in eligible
                           if row.label == 1 and dimensions[row.image_id] == (1024, 1024)
                           and row.image_id not in used), key=sort_key)
    if min(len(donors), len(replacements)) < SWAPS:
        raise ValueError(f"Expected {SWAPS} independent source swaps, got 512={len(donors)}, 1024={len(replacements)}")
    pairs = tuple(zip(donors[:SWAPS], replacements[:SWAPS], strict=True))
    by_donor = {old.image_id: new for old, new in pairs}
    train = [by_donor.get(row.image_id, row) for row in original]
    return train, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--matched-reference", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    deadline = time.monotonic() + 60 * 60
    samples, labels, sizes, _, _, full, _, split = prepare_data()
    eligible, _ = training_split([samples[i] for i in full.tolist()])
    allowed = {row.image_id for row in eligible}
    fit_ids = {i for i in full.tolist() if samples[i].image_id in allowed}
    original, anchors, holdout = next((train, calibration, valid)
                                      for name, train, calibration, valid
                                      in source_groups(samples, labels, sizes, len(full), fit_ids)
                                      if name == FOLD)
    control = read_json(args.matched_reference / "summary.json")
    table = source_codec_table(original)
    if (control["stage"], control["variant"], control["split_sha256"], control["epochs"],
            control["train_count"], control["calibration_count"], tuple(map(tuple, control["codec_table"]))) != (
            "training_complete", CONV_MODEL, split, SOURCE_EPOCHS, len(original), len(anchors), table):
        raise ValueError("Archived control does not match the reconstructed protocol")
    train, swaps = source_replacement(samples, sizes, eligible, original, anchors)
    train_ids = {row.image_id for row in train}
    reserved = {row.image_id for row in (*anchors, *holdout)}
    if len(train_ids) != len(original) or train_ids & reserved:
        raise ValueError("Overlapping source exposure split")

    originals = {new.image_id: old for old, new in swaps}

    def matched_acquisitions(image, row):
        # Both source sizes use the same scaling rule. Keep the donor's
        # assigned scale, interpolation and codec strength in its batch slot.
        return native_acquisitions(image, originals.get(row.image_id, row))

    cache = partial(cache_spatial_views, acquisitions=matched_acquisitions)
    train_one(args.output / FOLD, CONV_MODEL, train, anchors, table, split, SOURCE_EPOCHS, device, deadline,
              cache_views=cache, source_replacements=[{"from": old.image_id, "to": new.image_id} for old, new in swaps])


if __name__ == "__main__":
    main()
