"""Choose one checkpoint on labeled data and compare its standalone results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import auc, roc_curve
import torch

from color_prediction_texture import MODELS as MASKED_MODELS, masked_input, model_for as masked_model_for
from contrastive_texture_base import (
    CLASS_CONTRASTIVE_MODEL, CROSS_CLASS_CONTRASTIVE_MODEL, MODEL as CONTRASTIVE_MODEL,
    MOMENTUM_CONTRASTIVE_MODEL, ContrastiveTexture,
)
from degradation_anchor_texture import MODEL as DEGRADATION_MODEL, DegradationAnchorTexture
from detection.data import jpeg_roundtrip
from detection.training import load_checkpoint
from lqy.codec_anchor import prepare_data
from lqy.codec_canonical import calibration_rules, transform, validation_halves
from lqy.codec_final import profile_gain
from lqy.source_holdout import source_folds
from lqy_compound_blend import COMPOUND, REPLAY, blend
from lqy_replay import PROFILES, metrics, read_json, write_csv
from lqy_resize_retrain import TEMPLATE, TEST_DIR, identity, prepare_views, read_test_ids, training_split
from lqy_specialist_gate import SCREEN
from multiscale_texture_base import MODEL as MULTISCALE_MODEL, MultiscaleTexture, native_scales
from native_patch_mixer import MODELS as MIXER_MODELS, model_for as patch_mixer_for
from native_texture_base import (
    DEEP_DEPTHS, DEEP_MODEL, MODEL, RANKED_MODEL, RESAMPLING_MODEL, SEED, WEIGHTED_MODEL, WIDE_CHANNELS, WIDE_MODEL,
    NativeTextureBase, ResamplingTexture, acquisition,
)
from patch_evidence_texture import (
    ADAPTIVE_CONTEXT_MODEL, ANCHOR_CONTEXT_MODEL, EVIDENCE_MODEL, GRID_MODEL, MULTIBAND_ANCHOR_MODEL,
    AdaptiveContextTexture, AnchorContextTexture, GridTexture, MultibandAnchorTexture,
    PatchEvidenceTexture, anchor_grid_input, grid_input,
)
from self_supervised_texture_base import (
    AUTOCORRELATION_MODEL, DIRECTIONAL_MODEL, DIRECTIONAL_TARGET_COUNT, MODEL as SELF_SUPERVISED_MODEL,
    PHASE_STEM_MODEL, PhaseStemTexture, SelfSupervisedTexture,
)
from spatial_multiband_fusion import MODEL as FUSION_MODEL, TextureFusion
from spatial_spectrum_texture import MODELS as SPATIAL_MODELS, SHUFFLED_MODEL, SpatialSpectrumTexture, spatial_input
from two_stage_texture_base import FINETUNED_MODEL, FROZEN_MODEL

TRAINED = Path("fqm/runs/native_texture_base_20261122")
EPOCHS = (6, 12, 18, 24)
COMPOUND_MODELS = (*MASKED_MODELS, *SPATIAL_MODELS, *MIXER_MODELS, FUSION_MODEL)
PATCH_MODELS = (GRID_MODEL, EVIDENCE_MODEL, ANCHOR_CONTEXT_MODEL, MULTIBAND_ANCHOR_MODEL,
                ADAPTIVE_CONTEXT_MODEL, DEGRADATION_MODEL, *COMPOUND_MODELS)
EXTRA_PROBE = "resize_webp"
CHROMA_PROBE = "resize_jpeg_420"
HELDOUT_CHROMA_PROBE = "alternate_scale_jpeg_420"
MASKED_SCREEN = (CHROMA_PROBE, "alternate_resize_jpeg", EXTRA_PROBE)


def calibrate_image(image, image_id):
    assignment = sha256(f"native-texture-anchor:{image_id}".encode()).digest()
    return acquisition(image, assignment)


def stress(profile, image, _image_id):
    if profile in (CHROMA_PROBE, HELDOUT_CHROMA_PROBE):
        (large, small, kernel, quality) = ((.84, 1.27, Image.Resampling.LANCZOS, 79)
                                          if profile == CHROMA_PROBE
                                          else (.69, 1.19, Image.Resampling.BILINEAR, 74))
        scale = large if min(image.size) >= 160 else small
        size = tuple(max(1, round(axis * scale)) for axis in image.size)
        return jpeg_roundtrip(image.resize(size, kernel), quality=quality, subsampling=2)
    return transform(image, profile)


def convert(samples):
    return [{"path": sample.path, "image_id": sample.image_id} for sample in samples]


def single_input(row, table, processing):
    first, second = prepare_views(row, table, processing)
    return (np.concatenate((first, second), axis=1),)


def multiscale_input(row, table, processing):
    with Image.open(row["path"]) as source:
        image = source.convert("RGB")
    return native_scales(processing(image, row["image_id"]), table)


@torch.inference_mode()
def score_many(models, rows, table, processing, device, *, render_row=single_input):
    prepare = partial(render_row, table=table, processing=processing)
    output = {epoch: [] for epoch in models}
    with ThreadPoolExecutor(max_workers=4) as threads:
        for offset in range(0, len(rows), 24):
            rendered = threads.map(prepare, rows[offset:offset + 24])
            inputs = [torch.from_numpy(np.stack(parts)).to(device) for parts in zip(*rendered, strict=True)]
            for epoch, model in models.items():
                score = model(*inputs).float().softmax(dim=1)[:, 1].cpu().numpy()
                output[epoch].append(score)
    return {epoch: np.concatenate(batches) for epoch, batches in output.items()}


def renderer_for(variant):
    if variant in MASKED_MODELS:
        return masked_input
    if variant in SPATIAL_MODELS:
        return partial(spatial_input, shuffle=variant == SHUFFLED_MODEL)
    if variant == FUSION_MODEL or variant in MIXER_MODELS:
        return spatial_input
    return {MULTISCALE_MODEL: multiscale_input, GRID_MODEL: grid_input, EVIDENCE_MODEL: grid_input,
            ANCHOR_CONTEXT_MODEL: anchor_grid_input, MULTIBAND_ANCHOR_MODEL: anchor_grid_input,
            ADAPTIVE_CONTEXT_MODEL: anchor_grid_input, DEGRADATION_MODEL: anchor_grid_input}.get(variant, single_input)


def restore(directory, epoch, device, *, variant=MODEL, weight_key="weights", expected_seed=SEED):
    model_class = {MODEL: NativeTextureBase, MULTISCALE_MODEL: MultiscaleTexture,
                   RESAMPLING_MODEL: ResamplingTexture, WEIGHTED_MODEL: NativeTextureBase,
                   RANKED_MODEL: NativeTextureBase,
                   SELF_SUPERVISED_MODEL: SelfSupervisedTexture,
                   AUTOCORRELATION_MODEL: SelfSupervisedTexture,
                   DIRECTIONAL_MODEL: partial(SelfSupervisedTexture, target_count=DIRECTIONAL_TARGET_COUNT),
                   PHASE_STEM_MODEL: PhaseStemTexture,
                   FROZEN_MODEL: NativeTextureBase, FINETUNED_MODEL: NativeTextureBase,
                   CONTRASTIVE_MODEL: ContrastiveTexture,
                   CLASS_CONTRASTIVE_MODEL: ContrastiveTexture,
                   CROSS_CLASS_CONTRASTIVE_MODEL: ContrastiveTexture,
                   MOMENTUM_CONTRASTIVE_MODEL: ContrastiveTexture,
                   GRID_MODEL: GridTexture, EVIDENCE_MODEL: PatchEvidenceTexture,
                   ANCHOR_CONTEXT_MODEL: AnchorContextTexture,
                   MULTIBAND_ANCHOR_MODEL: MultibandAnchorTexture,
                   ADAPTIVE_CONTEXT_MODEL: AdaptiveContextTexture,
                   DEGRADATION_MODEL: DegradationAnchorTexture,
                   FUSION_MODEL: TextureFusion,
                   **dict.fromkeys(SPATIAL_MODELS, SpatialSpectrumTexture),
                   WIDE_MODEL: partial(NativeTextureBase, channels=WIDE_CHANNELS),
                   DEEP_MODEL: partial(NativeTextureBase, depths=DEEP_DEPTHS)}
    checkpoint = load_checkpoint(directory / f"epoch-{epoch}.pt")
    if (checkpoint["variant"], checkpoint["seed"], checkpoint["epoch"]) != (variant, expected_seed, epoch):
        raise ValueError("Unexpected training checkpoint")
    if weight_key not in checkpoint:
        raise ValueError(f"Checkpoint {epoch} does not contain {weight_key}")
    if variant in MASKED_MODELS:
        model = masked_model_for(variant)
    elif variant in MIXER_MODELS:
        model = patch_mixer_for(variant)
    else:
        model = model_class[variant]()
    model = model.to(device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint[weight_key])
    return model.eval()


def decision_scores(probabilities, threshold):
    from lqy.codec_anchor import recenter
    return recenter(probabilities, threshold)


def reference_scores(ids, truth, evaluation, profiles=PROFILES, *, filename="validation_scores.npz"):
    if evaluation is not None:
        with np.load(evaluation / filename) as previous:
            np.testing.assert_array_equal(previous["ids"], ids)
            np.testing.assert_array_equal(previous["labels"], truth)
            return {profile: previous[f"{profile}_single"] for profile in profiles}
    with np.load(REPLAY / "validation_scores.npz") as ref, np.load(COMPOUND / "validation_scores.npz") as compound:
        for stored in (ref, compound):
            np.testing.assert_array_equal(stored["ids"], ids)
            np.testing.assert_array_equal(stored["labels"], truth)
        return {profile: blend(ref[f"{profile}_base"], ref[f"{profile}_replacement"], compound[profile])[1]
                for profile in profiles}


def matched_real_recall(truth, baseline, candidate):
    real = truth == 0
    target_count = int(np.count_nonzero(baseline[real] <= .5))

    def recalls(scores):
        # Keep tied real scores together and accept at least as many real images as the baseline.
        cutoff = np.sort(scores[real])[target_count - 1] if target_count else -np.inf
        return {"recall_real": float(np.mean(scores[real] <= cutoff)),
                "recall_fake": float(np.mean(scores[~real] > cutoff))}

    return {"target_recall_real": target_count / int(real.sum()),
            "baseline": recalls(baseline), "single_model": recalls(candidate)}


def low_false_positive_area(truth, scores):
    lower, upper = .05, .10
    fpr, tpr, _ = roc_curve(truth, scores, drop_intermediate=False)
    interpolated_fpr = np.sort(np.r_[fpr, lower, upper])
    keep = (interpolated_fpr >= lower) & (interpolated_fpr <= upper)
    # Preserve vertical ROC steps because the area on either side can differ.
    ordinates = np.r_[tpr, np.interp((lower, upper), fpr, tpr)]
    ordered = ordinates[np.argsort(np.r_[fpr, lower, upper], kind="stable")]
    return float(auc(interpolated_fpr[keep], ordered[keep]) / (upper - lower))


def select_compound_epoch(models, score, selection_rows, selection_labels, anchors, anchor_labels, table, device):
    fit = {epoch: {} for epoch in models}
    for profile in MASKED_SCREEN:
        print(f"Selecting checkpoint: {profile}", flush=True)
        probabilities = score(models, selection_rows, table, partial(stress, profile), device)
        for epoch, values in probabilities.items():
            fit[epoch][profile] = {"mean_fake_recall_at_real_90_to_95": low_false_positive_area(selection_labels, values)}

    def ranking(epoch):
        areas = [row["mean_fake_recall_at_real_90_to_95"] for row in fit[epoch].values()]
        return min(areas), float(np.mean(areas)), -epoch

    best = max(models, key=ranking)
    threshold = calibrate_compound_model(models[best], score, anchors, anchor_labels, table, device)
    return best, threshold, fit


def calibrate_compound_model(model, score, anchors, anchor_labels, table, device):
    calibration_profiles = ("native", "jpeg76", *MASKED_SCREEN)
    calibration = [score({0: model}, anchors, table, partial(stress, profile), device)[0]
                   for profile in calibration_profiles]
    return calibration_rules(np.concatenate(calibration), np.tile(anchor_labels, len(calibration)))["both_class"]


def evaluate_size_panel(rows, truth, selected_score, baseline_score, comparison_evaluation):
    profiles = (*MASKED_SCREEN, HELDOUT_CHROMA_PROBE)
    ids = [row["image_id"] for row in rows]
    comparison = (reference_scores(ids, truth, comparison_evaluation, profiles,
                                   filename="source_validation_scores.npz")
                  if comparison_evaluation is not None else None)
    saved, confirmation, pairs = {}, {}, []
    for profile in profiles:
        transform_image = partial(stress, profile)
        candidate = selected_score(rows, transform_image)
        baseline = baseline_score(rows, transform_image)
        report = {
            "single_model": metrics(truth, candidate),
            "baseline": metrics(truth, baseline),
            "matched_real_recall_diagnostic": matched_real_recall(truth, baseline, candidate),
        }
        if comparison is not None:
            reference = comparison[profile]
            pairs.append((reference, candidate))
            report["comparison_model"] = metrics(truth, reference)
            report["paired_accuracy_vs_comparison"] = profile_gain(truth, [(reference, candidate)])
            report["matched_real_recall_vs_comparison"] = matched_real_recall(truth, reference, candidate)
            saved[f"{profile}_comparison"] = reference
        confirmation[profile] = report
        saved[f"{profile}_single"] = candidate
        saved[f"{profile}_baseline"] = baseline
        print(f"Size panel {profile}: real {report['single_model']['recall_real']:.2%}, "
              f"generated {report['single_model']['recall_fake']:.2%}", flush=True)
    result = {"count": len(rows), "confirmation": confirmation}
    if pairs:
        result["compound_gain_vs_comparison"] = profile_gain(truth, pairs)
    return result, {"ids": ids, "labels": truth, **saved}


def size_cohort_results(truth, short_sides, models):
    groups = {"small_real": (truth == 0) & (short_sides < 160)}
    for side in np.unique(short_sides[truth == 1]):
        groups[f"generated_{side}"] = (truth == 1) & (short_sides == side)
    report = {}
    for name, mask in groups.items():
        if not mask.any():
            continue
        correct = {key: int(((scores[mask] > .5) == truth[mask]).sum()) for key, scores in models.items()}
        count = int(mask.sum())
        report[name] = {"count": count, "correct": correct,
                        "recall": {key: hits / count for key, hits in correct.items()}}
    return report


def export_candidate(path, score, model, epoch, threshold, table, device):
    rows = read_test_ids(TEMPLATE, TEST_DIR)
    ids = [row["image_id"] for row in rows]
    with TEMPLATE.open(newline="") as file:
        template_ids = [row["image_id"] for row in csv.DictReader(file)]
    if len(ids) != 1000 or len(set(ids)) != 1000 or ids != template_ids:
        raise ValueError("Test IDs must match the 1,000 unique template IDs in order")

    raw = score({epoch: model}, rows, table, identity, device)[epoch]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid test probabilities")
    decisions = decision_scores(raw, threshold)
    write_csv(path, ids, decisions)
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    expected = [(image_id, str(int(fake))) for image_id, fake in zip(ids, decisions > .5, strict=True)]
    if reader.fieldnames != ["image_id", "label"] or [(row["image_id"], row["label"]) for row in rows] != expected:
        raise ValueError("Candidate CSV failed template or binary-label verification")
    print(f"Verified 1,000 template rows: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trained", default=TRAINED, type=Path)
    parser.add_argument("--training-job", default=7102, type=int)
    parser.add_argument("--reference-evaluation", type=Path)
    parser.add_argument("--comparison-evaluation", type=Path)
    parser.add_argument("--extra-probe-reference", type=Path, help="frozen training run for the resize-WebP probe")
    parser.add_argument("--baseline-online", default=.646, type=float)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--checkpoint-epochs", type=int, nargs="+", default=EPOCHS)
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--reserve-native-1024", action="store_true")
    args = parser.parse_args()
    if args.extra_probe_reference is not None and args.reference_evaluation is None:
        parser.error("--extra-probe-reference requires --reference-evaluation")
    if args.candidate is not None and args.candidate.exists():
        raise FileExistsError(args.candidate)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    samples, labels, sizes, _, _, full, table, split = prepare_data()
    completed = read_json(args.trained / "summary.json")
    if completed["split_sha256"] != split or completed["stage"] != "training_complete":
        raise ValueError("Expected a complete single-model training run on the same split")
    variant = completed["variant"]
    compound_protocol = variant in COMPOUND_MODELS
    if compound_protocol and args.extra_probe_reference is None:
        parser.error("Compound evaluation requires --extra-probe-reference")
    raw_at_same_epoch = args.weights == "ema"
    if raw_at_same_epoch and (not compound_protocol or not completed.get("ema_decay")):
        parser.error("EMA comparison requires a compound model trained with EMA enabled")
    if args.reserve_native_1024 and not compound_protocol:
        parser.error("--reserve-native-1024 requires compound checkpoint selection")
    table = completed.get("codec_table", table)
    epochs = args.checkpoint_epochs
    weight_key = "ema_weights" if raw_at_same_epoch else "weights"
    models = {epoch: restore(args.trained, epoch, device, variant=variant, weight_key=weight_key) for epoch in epochs}
    score = partial(score_many, render_row=renderer_for(variant))
    _, anchors = training_split([samples[i] for i in full.tolist()])
    anchor_labels = np.asarray([row.label for row in anchors])
    selection, heldout = validation_halves(samples, labels, sizes, len(full))
    size_panel = None
    if args.reserve_native_1024:
        size_panel = source_folds(samples, labels, sizes, len(full))["native_1024"][2].tolist()
        if set(size_panel) & set(heldout):
            raise ValueError("Size panel overlaps the standard confirmation split")
        held_indices = set(size_panel)
        selection = [index for index in selection if index not in held_indices]
    selection_rows = convert([samples[i] for i in selection])
    selection_labels = labels[selection].numpy()
    if compound_protocol:
        best, threshold, fit = select_compound_epoch(
            models, score, selection_rows, selection_labels, convert(anchors), anchor_labels, table, device)
    else:
        calibration = score(models, convert(anchors), table, calibrate_image, device)
        thresholds = {epoch: calibration_rules(values, anchor_labels)["both_class"]
                      for epoch, values in calibration.items()}
        fit = {epoch: {} for epoch in epochs}
        for profile in SCREEN:
            print(f"Selecting checkpoint: {profile}", flush=True)
            values = score(models, selection_rows, table, partial(stress, profile), device)
            for epoch, probability in values.items():
                fit[epoch][profile] = metrics(selection_labels, decision_scores(probability, thresholds[epoch]))

        def ranking(epoch):
            accuracy = [scores["accuracy"] for scores in fit[epoch].values()]
            return min(accuracy), float(np.mean(accuracy)), -epoch

        best = max(epochs, key=ranking)
        threshold = thresholds[best]
    print(f"Selected epoch {best}, threshold {threshold:.6f}", flush=True)

    model = models[best]
    del models
    selected_models = {best: model}
    if raw_at_same_epoch:
        raw_model = restore(args.trained, best, device, variant=variant)
        raw_threshold = calibrate_compound_model(raw_model, score, convert(anchors), anchor_labels, table, device)
        selected_models["raw"] = raw_model

    truth = labels[heldout].numpy()
    rows = convert([samples[i] for i in heldout])
    ids = [row["image_id"] for row in rows]
    held, pairs, all_scores = {}, [], {}
    references = reference_scores(ids, truth, args.reference_evaluation)
    comparison = (reference_scores(ids, truth, args.comparison_evaluation)
                  if args.comparison_evaluation is not None else None)
    profiles = PROFILES
    if args.extra_probe_reference is not None:
        extra_profiles = (EXTRA_PROBE, CHROMA_PROBE, HELDOUT_CHROMA_PROBE) if compound_protocol else (EXTRA_PROBE,)
        profiles = (*PROFILES, *extra_profiles)
        folder = args.extra_probe_reference
        frozen_training = read_json(folder / "summary.json")
        if frozen_training["split_sha256"] != split:
            raise ValueError("Extra-probe reference must use the same labeled split")
        frozen_evaluation = read_json(args.reference_evaluation / "summary.json")
        epoch = frozen_evaluation["selected_epoch"]
        frozen_model = restore(folder, epoch, device, variant=frozen_training["variant"])
        frozen_table = frozen_training.get("codec_table", table)
        for profile in extra_profiles:
            raw = score_many({epoch: frozen_model}, rows, frozen_table, partial(stress, profile), device,
                             render_row=renderer_for(frozen_training["variant"]))[epoch]
            references[profile] = decision_scores(raw, frozen_evaluation["selected_threshold"])
        if comparison is not None:
            comparison.update(reference_scores(ids, truth, args.comparison_evaluation, extra_profiles))
    for profile in profiles:
        print(f"Evaluating on separate images: {profile}", flush=True)
        probs = score(selected_models, rows, table, partial(stress, profile), device)
        candidate = decision_scores(probs[best], threshold)
        baseline = references[profile]
        after, before = metrics(truth, candidate), metrics(truth, baseline)
        delta = {key: 100 * (after[key] - before[key]) for key in ("accuracy", "recall_real", "recall_fake")}
        held[profile] = {"single_model": after, "baseline": before, "delta_percentage_points": delta}
        if comparison is not None:
            held[profile]["comparison_model"] = metrics(truth, comparison[profile])
        if raw_at_same_epoch:
            raw = decision_scores(probs["raw"], raw_threshold)
            held[profile]["raw_same_epoch"] = metrics(truth, raw)
            held[profile]["ema_vs_raw_same_epoch"] = profile_gain(truth, [(raw, candidate)])
            all_scores[f"{profile}_raw_same_epoch"] = raw
        if profile in ("alternate_resize_jpeg", EXTRA_PROBE, CHROMA_PROBE, HELDOUT_CHROMA_PROBE):
            matched = matched_real_recall(truth, baseline, candidate)
            if compound_protocol:
                held[profile]["paired_accuracy"] = profile_gain(truth, [(baseline, candidate)])
            if comparison is not None:
                matched["comparison_model"] = matched_real_recall(truth, baseline, comparison[profile])["single_model"]
            held[profile]["matched_real_recall_diagnostic"] = matched
            if variant in PATCH_MODELS:
                short_sides = np.array([min(sizes[i]) for i in heldout])
                breakdown = {"baseline": baseline, "single_model": candidate}
                if comparison is not None:
                    breakdown["comparison_model"] = comparison[profile]
                held[profile]["size_cohorts"] = size_cohort_results(truth, short_sides, breakdown)
        if profile in PROFILES:
            pairs.append((baseline, candidate))
        all_scores[f"{profile}_single"] = candidate
        all_scores[f"{profile}_baseline"] = baseline
        print(f"{profile}: accuracy {after['accuracy']:.2%} ({delta['accuracy']:+.2f} pp), "
              f"real {after['recall_real']:.2%} ({delta['recall_real']:+.2f} pp), "
              f"generated {after['recall_fake']:.2%} ({delta['recall_fake']:+.2f} pp)", flush=True)
    report = {"training_job": args.training_job, "trained": str(args.trained),
              "weights": args.weights,
              "baseline_online": args.baseline_online, "selection": fit,
              "selected_epoch": best, "selected_threshold": threshold,
              "confirmation": held, "gain": profile_gain(truth, pairs)}
    if compound_protocol:
        compound = (*MASKED_SCREEN, HELDOUT_CHROMA_PROBE)
        report["compound_gain"] = profile_gain(truth, [(references[p], all_scores[f"{p}_single"]) for p in compound])
        if raw_at_same_epoch:
            report["raw_same_epoch_threshold"] = raw_threshold
            report["ema_vs_raw_same_epoch_compound"] = profile_gain(
                truth, [(all_scores[f"{p}_raw_same_epoch"], all_scores[f"{p}_single"]) for p in compound])
    if args.comparison_evaluation is not None:
        report["comparison_evaluation"] = str(args.comparison_evaluation)
        if compound_protocol:
            report["compound_gain_vs_comparison"] = profile_gain(
                truth, [(comparison[p], all_scores[f"{p}_single"]) for p in compound])
    if size_panel is not None:
        def panel_scores(model, model_epoch, cutoff, model_table, renderer, panel_rows, processing):
            raw = score_many({model_epoch: model}, panel_rows, model_table, processing, device,
                             render_row=renderer)[model_epoch]
            return decision_scores(raw, cutoff)

        candidate_panel = partial(panel_scores, model, best, threshold, table, renderer_for(variant))
        baseline_panel = partial(panel_scores, frozen_model, epoch, frozen_evaluation["selected_threshold"],
                                 frozen_table, renderer_for(frozen_training["variant"]))
        report["native_1024_panel"], panel_scores_data = evaluate_size_panel(
            convert([samples[i] for i in size_panel]), labels[size_panel].numpy(),
            candidate_panel, baseline_panel, args.comparison_evaluation)
        np.savez(args.output / "source_validation_scores.npz", **panel_scores_data)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(args.output / "validation_scores.npz", ids=ids, labels=truth, **all_scores)
    print(json.dumps({"selected_epoch": best, "gain": report["gain"]}), flush=True)
    if args.candidate is not None:
        export_candidate(args.candidate, score, model, best, threshold, table, device)


if __name__ == "__main__":
    main()
