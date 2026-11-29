"""Select and review a standalone field detector on labeled images."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from detection.training import load_checkpoint
from evaluate_native_texture_base import (
    CHROMA_PROBE, EXTRA_PROBE, HELDOUT_CHROMA_PROBE, MASKED_SCREEN, convert, decision_scores,
    export_candidate, matched_real_recall, profile_gain, reference_scores, restore, score_many,
    select_compound_epoch, size_cohort_results, stress,
)
from lqy.codec_anchor import prepare_data
from lqy.codec_canonical import validation_halves
from lqy_replay import PROFILES, metrics, read_json
from lqy_resize_retrain import training_split
from native_texture_base import SEED
from patch_evidence_texture import ANCHOR_CONTEXT_MODEL, anchor_grid_input
from signed_residual_field_base import MODEL as SIGNED_MODEL, SignedResidualNet, signed_input
from spectral_field_base import EPOCHS, MODEL as SPECTRAL_MODEL, SpectralFieldNet, field_input


EXTRA_PROFILES = (EXTRA_PROBE, CHROMA_PROBE, HELDOUT_CHROMA_PROBE)
MODELS = {
    SPECTRAL_MODEL: (SpectralFieldNet, field_input),
    SIGNED_MODEL: (SignedResidualNet, signed_input),
}


def load_field_checkpoint(directory, epoch, device, variant):
    checkpoint = load_checkpoint(directory / f"epoch-{epoch}.pt")
    if (checkpoint["variant"], checkpoint["seed"], checkpoint["epoch"]) != (variant, SEED, epoch):
        raise ValueError("Unexpected field checkpoint")
    model = MODELS[variant][0]().to(device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--reference-trained", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.candidate is not None and args.candidate.exists():
        raise FileExistsError(args.candidate)
    output = args.trained / "evaluation"
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    samples, labels, sizes, _, _, full, table, split = prepare_data()
    completed = read_json(args.trained / "summary.json")
    baseline_training = read_json(args.reference_trained / "summary.json")
    baseline_evaluation = read_json(args.reference_evaluation / "summary.json")
    if (completed["split_sha256"] != split or completed["stage"] != "training_complete"
            or baseline_training["split_sha256"] != split):
        raise ValueError("Expected complete training and a reference on the same labeled split")
    variant = completed["variant"]
    models = {epoch: load_field_checkpoint(args.trained, epoch, device, variant) for epoch in range(1, EPOCHS + 1)}
    score = partial(score_many, render_row=MODELS[variant][1])
    _, anchors = training_split([samples[i] for i in full.tolist()])
    selection, heldout = validation_halves(samples, labels, sizes, len(full))
    best, threshold, selection_metrics = select_compound_epoch(
        models, score, convert([samples[i] for i in selection]), labels[selection].numpy(),
        convert(anchors), np.array([row.label for row in anchors]), table, device,
    )
    model = models[best]
    del models
    print(f"Selected epoch {best}, threshold {threshold:.6f}", flush=True)
    rows = convert([samples[i] for i in heldout])
    ids = [row["image_id"] for row in rows]
    truth = labels[heldout].numpy()
    short_sides = np.array([min(sizes[i]) for i in heldout])
    baseline_epoch = baseline_evaluation["selected_epoch"]
    baseline = restore(args.reference_trained, baseline_epoch, device, variant=ANCHOR_CONTEXT_MODEL)
    baseline_table = baseline_training.get("codec_table", table)
    references = reference_scores(ids, truth, args.reference_evaluation)
    confirmation, scores = {}, {}
    for profile in (*PROFILES, *EXTRA_PROFILES):
        processing = partial(stress, profile)
        candidate = decision_scores(score({best: model}, rows, table, processing, device)[best], threshold)
        if profile not in references:
            raw = score_many({baseline_epoch: baseline}, rows, baseline_table, processing, device,
                             render_row=anchor_grid_input)[baseline_epoch]
            references[profile] = decision_scores(raw, baseline_evaluation["selected_threshold"])
        reference = references[profile]
        candidate_metrics = metrics(truth, candidate)
        confirmation[profile] = {
            "single_model": candidate_metrics,
            "baseline": metrics(truth, reference),
            "paired_accuracy": profile_gain(truth, [(reference, candidate)]),
            "matched_real_recall_diagnostic": matched_real_recall(truth, reference, candidate),
            "size_cohorts": size_cohort_results(truth, short_sides, {"single_model": candidate, "baseline": reference}),
        }
        scores[f"{profile}_single"] = candidate
        scores[f"{profile}_baseline"] = reference
        print(f"{profile}: accuracy {candidate_metrics['accuracy']:.2%}, "
              f"real {candidate_metrics['recall_real']:.2%}, generated {candidate_metrics['recall_fake']:.2%}", flush=True)
    report = {
        "baseline_online": .787, "selected_epoch": best, "selected_threshold": threshold,
        "selection": selection_metrics, "confirmation": confirmation,
        "gain": profile_gain(truth, [(references[p], scores[f"{p}_single"]) for p in PROFILES]),
        "compound_gain": profile_gain(truth, [(references[p], scores[f"{p}_single"])
                                              for p in (*MASKED_SCREEN, HELDOUT_CHROMA_PROBE)]),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(output / "validation_scores.npz", ids=ids, labels=truth, **scores)
    if args.candidate is not None:
        export_candidate(args.candidate, score, model, best, threshold, table, device)


if __name__ == "__main__":
    main()
