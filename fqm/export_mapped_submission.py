"""Port a validated submission onto the new dataset IDs.

The new test set was produced from the old one by
``center_crop_to_square -> resize(512, LANCZOS) -> PNG``; the bijection is stored in
``runs/audit_new_20261125/id_mapping.csv`` and was verified pixel-for-pixel on all
1,000 files. This script only renames the rows of an existing submission file; it
does not use test labels and does not train anything.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "dataset-new" / "sample_submission.csv"
MAPPING = ROOT / "fqm" / "runs" / "audit_new_20261125" / "id_mapping.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path, help="submission written for the old image_*.jpg ids")
    parser.add_argument("output", type=Path, nargs="?",
                        default=ROOT / "fqm" / "submissions" / "exp-new-id-mapped-20261125.csv")
    args = parser.parse_args()

    with args.old.open(newline="") as file:
        old = {row["image_id"]: int(float(row["label"])) for row in csv.DictReader(file)}
    with MAPPING.open(newline="") as file:
        mapping = {row["image_id"]: row["old_image_id"] for row in csv.DictReader(file)}
    with TEMPLATE.open(newline="") as file:
        ids = [row["image_id"] for row in csv.DictReader(file)]

    missing = [i for i in ids if i not in mapping or mapping[i] not in old]
    if missing:
        raise SystemExit(f"{len(missing)} template ids cannot be mapped, e.g. {missing[:3]}")
    rows = [{"image_id": i, "label": old[mapping[i]]} for i in ids]
    if len({r["image_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate ids in output")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "label"])
        writer.writeheader()
        writer.writerows(rows)
    positives = sum(r["label"] for r in rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    print(f"label 0: {len(rows) - positives}  label 1: {positives}")


if __name__ == "__main__":
    main()
