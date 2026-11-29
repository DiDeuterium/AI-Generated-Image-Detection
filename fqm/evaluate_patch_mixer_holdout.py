"""Evaluate fixed-epoch source holdouts without using the groups for model selection."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_native_texture_base import (
    CHROMA_PROBE, HELDOUT_CHROMA_PROBE, MASKED_SCREEN, calibrate_compound_model, convert, decision_scores,
    low_false_positive_area, matched_real_recall, profile_gain, reference_scores, renderer_for, restore,
    score_many, stress,
)
from lqy.codec_anchor import prepare_data
from lqy_replay import metrics, read_json
from lqy_resize_retrain import training_split
from native_patch_mixer import MODELS, SOURCE_EPOCHS, source_groups
from patch_evidence_texture import ANCHOR_CONTEXT_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--reference-trained", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--source-fold", choices=("marked_256", "native_1024"))
    parser.add_argument("--matched-reference", type=Path)
    args = parser.parse_args()
    if args.matched_reference is not None and args.source_fold is None:
        parser.error("--matched-reference requires --source-fold")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    samples, labels, sizes, _, _, full, table, split = prepare_data()
    eligible, _ = training_split([samples[i] for i in full.tolist()])
    eligible_ids = {row.image_id for row in eligible}
    fit_ids = {i for i in full.tolist() if samples[i].image_id in eligible_ids}
    baseline_summary = read_json(args.reference_evaluation / "summary.json")
    baseline_training = read_json(args.reference_trained / "summary.json")
    if baseline_training["split_sha256"] != split:
        raise ValueError("Unexpected reference split")
    baseline_epoch = baseline_summary["selected_epoch"]
    baseline = restore(args.reference_trained, baseline_epoch, device, variant=ANCHOR_CONTEXT_MODEL)
    baseline_table = baseline_training.get("codec_table", table)
    baseline_score = partial(score_many, render_row=renderer_for(ANCHOR_CONTEXT_MODEL))

    for name, train, calibration, holdout in source_groups(samples, labels, sizes, len(full), fit_ids):
        if args.source_fold is not None and name != args.source_fold:
            continue
        folder = args.trained / name
        summary = read_json(folder / "summary.json")
        variant = summary["variant"]
        if (variant not in MODELS or summary["split_sha256"] != split or summary["stage"] != "training_complete"
                or summary["epochs"] != SOURCE_EPOCHS or summary["train_count"] != len(train)
                or summary["calibration_count"] != len(calibration)):
            raise ValueError(f"Unexpected source training summary: {folder}")
        candidate = restore(folder, SOURCE_EPOCHS, device, variant=variant)
        score = partial(score_many, render_row=renderer_for(variant))
        codec_table = summary["codec_table"]
        threshold = calibrate_compound_model(candidate, score, convert(calibration),
                                             np.asarray([row.label for row in calibration]), codec_table, device)
        ids = [row.image_id for row in holdout]
        truth = np.asarray([row.label for row in holdout])
        rows = convert(holdout)
        profiles = (*MASKED_SCREEN, HELDOUT_CHROMA_PROBE)
        matched = (reference_scores(ids, truth, args.matched_reference, profiles)
                   if args.matched_reference is not None else None)
        confirmation, saved = {}, {}
        for profile in profiles:
            processing = partial(stress, profile)
            p = score({0: candidate}, rows, codec_table, processing, device)[0]
            raw_baseline = baseline_score({0: baseline}, rows, baseline_table, processing, device)[0]
            reference = decision_scores(raw_baseline, baseline_summary["selected_threshold"])
            decisions = decision_scores(p, threshold)
            candidate_metrics = metrics(truth, decisions)
            confirmation[profile] = {
                "single_model": candidate_metrics,
                "full_data_reference": metrics(truth, reference),
                "matched_real_recall_vs_full_data_reference": matched_real_recall(truth, reference, decisions),
                "mean_fake_recall_at_real_90_to_95": low_false_positive_area(truth, p),
            }
            if matched is not None:
                comparison = matched[profile]
                confirmation[profile]["matched_data_reference"] = metrics(truth, comparison)
                confirmation[profile]["paired_gain_vs_matched_data_reference"] = profile_gain(
                    truth, [(comparison, decisions)])
                confirmation[profile]["matched_real_recall_vs_matched_data_reference"] = matched_real_recall(
                    truth, comparison, decisions)
                saved[f"{profile}_matched_data_reference"] = comparison
            saved[f"{profile}_single"] = decisions
            saved[f"{profile}_full_data_reference"] = reference
            print(f"{name} {profile}: accuracy {candidate_metrics['accuracy']:.2%}, "
                  f"real {candidate_metrics['recall_real']:.2%}, generated {candidate_metrics['recall_fake']:.2%}", flush=True)
        output = folder / "evaluation"
        output.mkdir(exist_ok=False)
        report = {"source_fold": name, "epoch": SOURCE_EPOCHS, "threshold": threshold,
                  "train_count": len(train), "calibration_count": len(calibration),
                  "heldout_count": len(holdout), "primary_profile": CHROMA_PROBE, "confirmation": confirmation}
        if matched is not None:
            report["matched_reference"] = str(args.matched_reference)
            report["compound_gain_vs_matched_data_reference"] = profile_gain(
                truth, [(matched[profile], saved[f"{profile}_single"]) for profile in profiles])
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez(output / "validation_scores.npz", ids=ids, labels=truth, **saved)


if __name__ == "__main__":
    main()
