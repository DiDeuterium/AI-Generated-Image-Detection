"""Train five seeds across five folds of the 0.787 anchor-context recipe."""
import argparse
from collections import defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch

from detection.training import seed_all
from evaluate_native_texture_base import (
    EXTRA_PROBE, CHROMA_PROBE, HELDOUT_CHROMA_PROBE, MASKED_SCREEN, calibrate_compound_model,
    convert, decision_scores, evaluate_size_panel, export_candidate, low_false_positive_area,
    matched_real_recall, profile_gain,
    reference_scores, restore, score_many, size_cohort_results, stress,
)
from lqy.codec_anchor import prepare_data
from lqy.codec_canonical import validation_halves
from lqy.codec_patch import labeled_data, tables_by_frequency
from lqy.source_holdout import source_folds
from lqy_replay import PROFILES, metrics, read_json
from native_texture_base import SEED, fit
from patch_evidence_texture import (
    ANCHOR_CONTEXT_MODEL, AnchorContextTexture, anchor_grid_input, cache_training_views, grid_loss,
)
from self_supervised_texture_base import texture_batch
from two_stage_texture_base import write_summary


SEEDS = (42, 17, 43, 97, 137)
FOLDS = 5
EPOCHS = 24
OOF_PROFILES = ("native", *MASKED_SCREEN)
EXTRA_PROFILES = (EXTRA_PROBE, CHROMA_PROBE, HELDOUT_CHROMA_PROBE)


def training_folds(samples):
    labels = np.asarray([sample.label for sample in samples])
    real = np.flatnonzero(labels == 0)
    fake = np.flatnonzero(labels == 1)
    if len(real) != len(fake) or len(real) % FOLDS:
        raise ValueError("Expected balanced labels with equally sized folds")
    real_folds = np.split(np.random.default_rng(SEED).permutation(real), FOLDS)
    sizes = []
    for index in fake:
        with Image.open(samples[index].path) as image:
            sizes.append(min(image.size))
    fake_split = StratifiedKFold(n_splits=FOLDS, random_state=SEED, shuffle=True)
    validation = [np.sort(np.r_[real_ids, fake[fake_idxs]])
                  for real_ids, (_, fake_idxs) in zip(real_folds, fake_split.split(fake, sizes), strict=True)]
    np.testing.assert_array_equal(np.sort(np.concatenate(validation)), np.arange(len(labels)))
    return [(np.setdiff1d(np.arange(len(labels)), val), val) for val in validation]


def fold_hash(samples, held):
    ids = "\n".join(samples[i].image_id for i in held)
    return sha256(ids.encode()).hexdigest()


def member_path(root, seed, fold):
    return root / f"seed-{seed}" / f"fold-{fold + 1}"


def select_fold_epoch(models, rows, truth, table, device):
    per_profile = {}
    for profile in MASKED_SCREEN:
        print(f"Selecting fold checkpoint: {profile}", flush=True)
        per_profile[profile] = score_many(
            models, rows, table, partial(stress, profile), device, render_row=anchor_grid_input)
    scores = {
        epoch: {profile: low_false_positive_area(truth, values[epoch]) for profile, values in per_profile.items()}
        for epoch in models
    }

    def rank(epoch):
        values = tuple(scores[epoch].values())
        return min(values), float(np.mean(values)), -epoch

    epoch = max(models, key=rank)
    selected = {profile: probabilities[epoch] for profile, probabilities in per_profile.items()}
    selected["native"] = score_many(
        {epoch: models[epoch]}, rows, table, partial(stress, "native"), device, render_row=anchor_grid_input)[epoch]
    return epoch, scores, selected


def train_fold(args, device):
    data, details = labeled_data()
    samples = data["train"]
    training, held = training_folds(samples)[args.fold - 1]
    train = [samples[i] for i in training]
    table, _ = tables_by_frequency(train)
    output = member_path(args.output, args.seed, args.fold - 1)
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 65 * 60
    seed_all(args.seed, device)
    model = AnchorContextTexture().to(device, memory_format=torch.channels_last)
    summary = {"variant": ANCHOR_CONTEXT_MODEL, "seed": args.seed, "fold": args.fold, "epochs": EPOCHS,
               "split_sha256": details["split_sha256"],
               "fold_sha256": fold_hash(samples, held), "train_count": len(training),
               "heldout_count": len(held), "codec_table": table[0], "gpu": torch.cuda.get_device_name(device)}
    write_summary(output, summary, "training")
    print(json.dumps(summary), flush=True)
    views = cache_training_views(train, table[0], deadline, include_anchors=True)
    labels = torch.tensor([row.label for row in train])
    fit(model, views, labels, output, device, EPOCHS, deadline, variant=ANCHOR_CONTEXT_MODEL,
        get_batch=texture_batch, loss_fn=grid_loss, seed=args.seed)
    del views, model
    validators = {epoch: restore(output, epoch, device, variant=ANCHOR_CONTEXT_MODEL, expected_seed=args.seed)
                  for epoch in range(1, EPOCHS + 1)}
    validation = [samples[i] for i in held]
    held_labels = np.asarray([row.label for row in validation])
    best, selection, predictions = select_fold_epoch(validators, convert(validation), held_labels, table[0], device)
    np.savez(output / "fold_scores.npz", ids=[row.image_id for row in validation], labels=held_labels,
             epoch=best, **predictions)
    summary.update(selected_epoch=best, selection=selection)
    print(f"Seed {args.seed}, fold {args.fold}: selected epoch {best}/{EPOCHS}", flush=True)
    write_summary(output, summary, "training_complete")


def restore_members(root, samples, folds, split, device):
    members, epochs = {}, {}
    for seed in SEEDS:
        for fold, (training, held) in enumerate(folds):
            directory = member_path(root, seed, fold)
            msg = read_json(directory / "summary.json")
            expected = {"variant": ANCHOR_CONTEXT_MODEL, "stage": "training_complete", "seed": seed,
                        "fold": fold + 1, "split_sha256": split, "fold_sha256": fold_hash(samples, held),
                        "train_count": len(training), "heldout_count": len(held), "epochs": EPOCHS}
            if any(msg.get(field) != value for field, value in expected.items()):
                raise ValueError(f"Unexpected fold summary: {directory}")
            selected_epoch = msg["selected_epoch"]
            if selected_epoch not in range(1, EPOCHS + 1):
                raise ValueError(f"Unexpected selected epoch: {directory}")
            model = restore(directory, selected_epoch, device, variant=ANCHOR_CONTEXT_MODEL, expected_seed=seed)
            members[seed, fold] = (model, tuple(map(tuple, msg["codec_table"])))
            epochs[seed, fold] = selected_epoch
    return members, epochs


def member_scores(members, rows, processing, device):
    by_table = defaultdict(dict)
    for identity, (model, table) in members.items():
        by_table[table][identity] = model
    result = {}
    for table, models in by_table.items():
        result.update(score_many(models, rows, table, processing, device, render_row=anchor_grid_input))
    return result


def ensemble_score(ensembles, rows, _, processing, device):
    return {key: np.mean(list(member_scores(members, rows, processing, device).values()), axis=0)
            for key, members in ensembles.items()}


def out_of_fold(root, train, folds, epochs, output):
    labels = np.asarray([row.label for row in train])
    saved = {"ids": [row.image_id for row in train], "labels": labels,
             "seeds": SEEDS, "fold": np.full(len(train), -1)}
    filled = {profile: np.empty((len(SEEDS), len(train)), dtype=np.float32) for profile in OOF_PROFILES}
    for fold, (_, held) in enumerate(folds):
        ids = [train[i].image_id for i in held]
        saved["fold"][held] = fold + 1
        for index, seed in enumerate(SEEDS):
            with np.load(member_path(root, seed, fold) / "fold_scores.npz") as scores:
                np.testing.assert_array_equal(scores["ids"], ids)
                np.testing.assert_array_equal(scores["labels"], labels[held])
                if scores["epoch"].item() != epochs[seed, fold]:
                    raise ValueError("Fold scores came from a different epoch")
                for profile, predictions in filled.items():
                    predictions[index, held] = scores[profile]
    summary = {}
    for profile, predictions in filled.items():
        saved[profile] = predictions
        summary[profile] = {"per_seed_auroc": {seed: roc_auc_score(labels, predictions[i])
                                                for i, seed in enumerate(SEEDS)},
                            "five_seed_oof_auroc": roc_auc_score(labels, predictions.mean(axis=0))}
        print(f"Out of fold {profile}: AUROC {summary[profile]['five_seed_oof_auroc']:.4f}", flush=True)
    np.savez(output / "out_of_fold_scores.npz", **saved)
    return summary


def ensemble(args, device):
    if args.candidate.exists():
        raise FileExistsError(args.candidate)
    samples, labels, sizes, _, _, full, table, split = prepare_data()
    train = samples[:len(full)]
    folds = training_folds(train)
    members, epochs = restore_members(args.output, train, folds, split, device)
    result = args.output / "ensemble"
    result.mkdir(exist_ok=True)
    oof_metrics = out_of_fold(args.output, train, folds, epochs, result)
    calibration, heldout = validation_halves(samples, labels, sizes, len(full))
    source_panel = source_folds(samples, labels, sizes, len(full))["native_1024"][2].tolist()
    panel_ids = set(source_panel)
    if panel_ids & set(heldout):
        raise ValueError("Validation panels overlap")
    calibration = [i for i in calibration if i not in panel_ids]
    threshold = calibrate_compound_model(members, ensemble_score, convert([samples[i] for i in calibration]),
                                         labels[calibration].numpy(), table, device)
    print(f"Threshold calibrated on {len(calibration)} independent labeled images: {threshold:.6f}", flush=True)
    baseline_meta = read_json(args.reference_evaluation / "summary.json")
    baseline_train = read_json(args.reference_trained / "summary.json")
    if baseline_train["split_sha256"] != split:
        raise ValueError("Baseline uses another split")
    baseline = restore(args.reference_trained, baseline_meta["selected_epoch"], device, variant=ANCHOR_CONTEXT_MODEL)
    baseline_table = baseline_train.get("codec_table", table)

    def baseline_score(rows, processing):
        prob = score_many({0: baseline}, rows, baseline_table, processing, device, render_row=anchor_grid_input)[0]
        return decision_scores(prob, baseline_meta["selected_threshold"])

    def selected_score(rows, processing):
        return decision_scores(ensemble_score({0: members}, rows, table, processing, device)[0], threshold)

    rows = convert([samples[i] for i in heldout])
    truth = labels[heldout].numpy()
    ids = [row["image_id"] for row in rows]
    side = np.array([min(sizes[i]) for i in heldout])
    references = reference_scores(ids, truth, args.reference_evaluation)
    confirmation, saved = {}, {}
    for profile in (*PROFILES, *EXTRA_PROFILES):
        processing = partial(stress, profile)
        candidate = selected_score(rows, processing)
        if profile not in references:
            references[profile] = baseline_score(rows, processing)
        reference = references[profile]
        candidate_metrics = metrics(truth, candidate)
        confirmation[profile] = {
            "ensemble": candidate_metrics, "baseline": metrics(truth, reference),
            "paired_accuracy": profile_gain(truth, [(reference, candidate)]),
            "matched_real_recall_diagnostic": matched_real_recall(truth, reference, candidate),
            "size_cohorts": size_cohort_results(truth, side, {"ensemble": candidate, "baseline": reference}),
        }
        saved[f"{profile}_ensemble"] = candidate
        saved[f"{profile}_baseline"] = reference
        print(f"{profile}: accuracy {candidate_metrics['accuracy']:.2%}, "
              f"real {candidate_metrics['recall_real']:.2%}, generated {candidate_metrics['recall_fake']:.2%}", flush=True)
    panel, panel_arrays = evaluate_size_panel(convert([samples[i] for i in source_panel]), labels[source_panel].numpy(),
                                             selected_score, baseline_score, None)
    compound = (*MASKED_SCREEN, HELDOUT_CHROMA_PROBE)
    report = {"seeds": SEEDS, "folds": FOLDS, "members": len(members),
              "selected_epochs": {seed: [epochs[seed, fold] for fold in range(FOLDS)] for seed in SEEDS},
              "rule": "mean_probability", "threshold": threshold, "baseline_online": .787,
              "calibration_count": len(calibration), "validation_count": len(rows), "out_of_fold": oof_metrics,
              "out_of_fold_used_to_select_epochs": True,
              "confirmation": confirmation, "native_1024_panel": panel,
              "compound_gain": profile_gain(truth, [(references[p], saved[f"{p}_ensemble"]) for p in compound])}
    (result / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(result / "validation_scores.npz", ids=ids, labels=truth, **saved)
    np.savez(result / "source_validation_scores.npz", **panel_arrays)
    export_candidate(args.candidate, ensemble_score, members, 0, threshold, table, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser("train")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument("--fold", type=int, choices=range(1, FOLDS + 1), required=True)
    evaluate = subcommands.add_parser("ensemble")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--reference-trained", type=Path, required=True)
    evaluate.add_argument("--reference-evaluation", type=Path, required=True)
    evaluate.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    if args.command == "train":
        train_fold(args, device)
    else:
        ensemble(args, device)


if __name__ == "__main__":
    main()
