"""How much of the train split is separable from encoding/geometry alone?

Fits three gradient-boosting probes on the labelled train split and reports
cross-validated accuracy: encoding + geometry cues, content/texture cues, both.
Test predictions are diagnostic only: the test labels are unknown here.
"""
import argparse
import csv
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

ENCODING = ["width", "height", "ar", "log_short", "quality", "sampling", "luma_sum",
            "has_icc", "exif_len", "block8", "parity", "bits_per_pixel",
            "png_chunk_count", "png_bitdepth"]
CONTAINER = ["quality", "sampling", "luma_sum", "has_icc", "exif_len", "png_bitdepth"]
GEOMETRY = ["width", "height", "ar", "log_short"]
ARTIFACT = ["block8", "parity", "bits_per_pixel", "png_chunk_count"]
CONTENT = ["laplacian", "lap_norm", "gray_std", "nyq", "high", "sat",
           "clip_low", "clip_high", "rgb_std"]


def load(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("width", "height", "quality", "sampling", "luma_sum", "exif_len"):
            row[key] = float(row[key]) if row.get(key, "") not in ("", None) else np.nan
        for key in ("ar", "block8", "parity", "bytes"):
            row[key] = float(row[key]) if row.get(key, "") not in ("", None) else np.nan
        for key in ("laplacian", "lap_norm", "gray_std", "nyq", "high", "sat",
                    "clip_low", "clip_high"):
            row[key] = float(row[key])
        row["has_icc"] = 1.0 if row["has_icc"] == "True" else 0.0
        row["log_short"] = np.log2(max(1.0, min(row["width"], row["height"])))
        row["bits_per_pixel"] = 8 * row["bytes"] / (row["width"] * row["height"])
        row["rgb_std"] = float(np.mean([float(v) for v in row["rgb_std"].strip("[]").split(",")]))
        row["png_bitdepth"] = float(row.get("png_bitdepth") or np.nan)
        row["png_chunk_count"] = float(row.get("png_chunk_count") or np.nan)
    return rows


def matrix(rows, keys):
    x = np.array([[r[k] for k in keys] for r in rows], dtype=np.float64)
    return np.nan_to_num(x, nan=-1.0, posinf=1e6, neginf=-1e6)


def probe(rows, keys, name):
    train = [r for r in rows if r["group"] in ("real", "fake")]
    y = np.array([1 if r["group"] == "fake" else 0 for r in train])
    x = matrix(train, keys)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = []
    for tr, va in skf.split(x, y):
        model = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        model.fit(x[tr], y[tr])
        scores.append((model.predict(x[va]) == y[va]).mean())
    print(f"{name:34s} CV accuracy {np.mean(scores):.4f} +- {np.std(scores):.4f}")
    model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x, y)
    test = [r for r in rows if r["group"] == "test"]
    prob = model.predict_proba(matrix(test, keys))[:, 1]
    for name_batch in ("jpg_w500", "jpg_square", "jpg_other", "PNG", "WEBP"):
        idx = [i for i, r in enumerate(test) if r["batch"] == name_batch]
        if idx:
            print(f"    test {name_batch:11s} n={len(idx):4d} mean P(fake)={prob[idx].mean():.3f} "
                  f"share>0.5={(prob[idx] > 0.5).mean():.3f}")
    print(f"    test overall P(fake) mean={prob.mean():.3f} share>0.5={(prob > 0.5).mean():.3f}")
    return prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    rows = load(args.csv)
    for row in rows:
        if row["group"] != "test":
            continue
        if row["fmt"] != "JPEG":
            row["batch"] = row["fmt"]
        elif row["width"] == 500:
            row["batch"] = "jpg_w500"
        elif row["width"] == row["height"]:
            row["batch"] = "jpg_square"
        else:
            row["batch"] = "jpg_other"
    print(Counter(r["batch"] for r in rows if r["group"] == "test"))
    probe(rows, CONTAINER, "container/meta tags only")
    probe(rows, GEOMETRY, "pixel dimensions only")
    probe(rows, ARTIFACT, "compression/resampling artifacts only")
    probe(rows, CONTENT, "content / texture only")
    probe(rows, ENCODING + CONTENT, "all cues")


if __name__ == "__main__":
    main()
