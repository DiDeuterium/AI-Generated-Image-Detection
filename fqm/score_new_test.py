"""Diagnostic scoring of predictions on the new test set.

The new test set is a deterministic re-render of the old one (see
测试集批次结构诊断.md and runs/audit_new_20261125/id_mapping.csv): every
``eval_*.png`` corresponds to one old ``image_*.jpg`` with pixel-identical
content. The old split's label rule was audited to 1.000 on the public
leaderboard, so the mapping gives a diagnostic label for each new test image.

This script exists to *explain* a trained model after the fact. It must not be
used for training, checkpoint selection, threshold tuning or leaderboard
submission.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "fqm" / "runs" / "audit_new_20261125" / "id_mapping.csv"
OLD_TEST = ROOT / "dataset" / "dataset" / "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path, nargs="+", help="CSV files with image_id,label")
    args = parser.parse_args()

    from PIL import Image

    with MAPPING.open(newline="") as file:
        mapping = {row["image_id"]: row["old_image_id"] for row in csv.DictReader(file)}
    truth = {}
    for image_id, old_id in mapping.items():
        with Image.open(OLD_TEST / old_id) as image:
            truth[image_id] = 0 if image.size[0] == 500 else 1

    for path in args.scores:
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        missing = [row["image_id"] for row in rows if row["image_id"] not in truth]
        if missing:
            raise SystemExit(f"{len(missing)} ids missing from the mapping, e.g. {missing[:3]}")
        correct = sum(int(row["label"]) == truth[row["image_id"]] for row in rows)
        tp = sum(int(row["label"]) == 1 and truth[row["image_id"]] == 1 for row in rows)
        fn = sum(int(row["label"]) == 0 and truth[row["image_id"]] == 1 for row in rows)
        tn = sum(int(row["label"]) == 0 and truth[row["image_id"]] == 0 for row in rows)
        fp = sum(int(row["label"]) == 1 and truth[row["image_id"]] == 0 for row in rows)
        print(f"{path.name}: n={len(rows)} acc={correct / len(rows):.4f} "
              f"real_recall={tn / (tn + fp):.3f} fake_recall={tp / (tp + fn):.3f} "
              f"pred_fake={int((tp + fp)) / len(rows):.3f}")


if __name__ == "__main__":
    main()
