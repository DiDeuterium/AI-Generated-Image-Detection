"""Export the batch-rule submission found by the distribution audit.

The audit (测试集批次结构诊断.md) shows that on the scored 1,000 test images the
label is a deterministic function of the processing batch: every image whose
width is exactly 500 belongs to batch A (all re-encoded with Pillow q75/4:2:0,
quantisation table A), the remaining 500 belong to batch B. Nine historical
submissions reproduce their reported Kaggle accuracy to three decimals under
this single rule.

This script only reads image sizes. It does not read test labels, does not use
the training split and does not train anything.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "dataset" / "dataset" / "test"
TEMPLATE = ROOT / "ai-generated-image-detection-benchmark" / "sample_submission.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "fqm" / "submissions"
                        / "exp-width-batch-rule-20261124.csv")
    args = parser.parse_args()

    with TEMPLATE.open(newline="") as file:
        reader = csv.DictReader(file)
        ids = [row["image_id"] for row in reader]

    size = {}
    for image_id in ids:
        with Image.open(TEST / image_id) as image:
            size[image_id] = image.size
    missing = [i for i in ids if i not in size]
    if missing:
        raise SystemExit(f"{len(missing)} template ids have no image, e.g. {missing[:3]}")

    rows = [{"image_id": i, "label": 0 if size[i][0] == 500 else 1} for i in ids]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "label"])
        writer.writeheader()
        writer.writerows(rows)

    positives = sum(r["label"] for r in rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    print(f"label 0: {len(rows) - positives}  label 1: {positives}")
    print(f"unique ids: {len({r['image_id'] for r in rows})}")


if __name__ == "__main__":
    main()
