"""Summarise the per-image audit into train/test distribution tables."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("width", "height", "bytes", "quality", "luma_sum", "luma_dc",
                    "chroma_sum", "exif_len", "orientation"):
            if row.get(key, "") != "":
                row[key] = int(row[key])
        for key in ("laplacian", "block8", "parity", "gray_std", "nyq", "high",
                    "sat", "clip_low", "clip_high"):
            row[key] = float(row[key])
        if row.get("lap_norm", "") != "":
            row["lap_norm"] = float(row["lap_norm"])
        row["has_icc"] = row["has_icc"] == "True"
        row["progressive"] = row.get("progressive", "False") == "True"
        row["square"] = row["width"] == row["height"]
        row["short"] = min(row["width"], row["height"])
        row["long"] = max(row["width"], row["height"])
        row["ar"] = round(row["width"] / row["height"], 3)
    return rows


def q(values, p=50):
    return float(np.percentile(values, p)) if values else float("nan")


def describe(rows, name, keys=("laplacian", "lap_norm", "block8", "parity", "nyq", "high",
                               "sat", "gray_std", "clip_low", "clip_high")):
    out = {"n": len(rows),
           "square_rate": round(np.mean([r["square"] for r in rows]), 4) if rows else None,
           "short_median": q([r["short"] for r in rows]),
           "long_median": q([r["long"] for r in rows]),
           "unique_sizes": len({(r["width"], r["height"]) for r in rows}),
           "formats": dict(Counter(r["fmt"] for r in rows)),
           "bytes_median_kb": round(q([r["bytes"] for r in rows]) / 1024, 1)}
    for key in keys:
        out[key] = {"p10": round(q([r[key] for r in rows], 10), 4),
                    "p50": round(q([r[key] for r in rows], 50), 4),
                    "p90": round(q([r[key] for r in rows], 90), 4)}
    if all(r["fmt"] == "JPEG" for r in rows):
        out["quality"] = dict(Counter(r["quality"] for r in rows))
        out["sampling"] = dict(Counter(r["sampling"] for r in rows))
        out["icc_rate"] = round(np.mean([r["has_icc"] for r in rows]), 4)
        out["exif_rate"] = round(np.mean([r["exif_len"] > 0 for r in rows]), 4)
        out["progressive_rate"] = round(np.mean([r["progressive"] for r in rows]), 4)
        out["quant_groups"] = dict(Counter(r["quant_hash"] for r in rows))
        out["markers"] = dict(Counter(r["markers"] for r in rows))
    return out


def table(rows, group_key, name):
    buckets = defaultdict(list)
    for row in rows:
        buckets[group_key(row)].append(row)
    print(f"\n=== {name} ===")
    header = f"{'group':38s} {'n':>5s} {'sq':>5s} {'short':>6s} {'long':>6s} {'size#':>6s} " \
             f"{'lap':>7s} {'lapN':>7s} {'blk8':>6s} {'par':>6s} {'nyq':>6s} {'sat':>6s} {'icc':>5s} {'exif':>5s}"
    print(header)
    for key, bucket in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        info = describe(bucket, key)
        print(f"{str(key)[:38]:38s} {info['n']:5d} {info['square_rate']:5.2f} "
              f"{info['short_median']:6.0f} {info['long_median']:6.0f} {info['unique_sizes']:6d} "
              f"{info['laplacian']['p50']:7.4f} {info['lap_norm']['p50']:7.4f} "
              f"{info['block8']['p50']:6.3f} "
              f"{info['parity']['p50']:6.3f} {info['nyq']['p50']:6.3f} {info['sat']['p50']:6.3f} "
              f"{info.get('icc_rate', float('nan')):5.2f} {info.get('exif_rate', float('nan')):5.2f}")
    return {str(k): describe(v, str(k)) for k, v in buckets.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    rows = load(args.csv)
    report = {}
    report["by_split"] = table(rows, lambda r: r["group"], "real / fake / test")
    jpeg = [r for r in rows if r["fmt"] == "JPEG"]
    report["jpeg_quant"] = table(
        jpeg, lambda r: (r["group"], f"{r['quality']:3d}", r["sampling"],
                         "icc" if r["has_icc"] else "noicc"),
        "JPEG: quality guess x chroma sampling x ICC")
    test = [r for r in rows if r["group"] == "test"]
    report["test_fmt"] = table(test, lambda r: r["fmt"], "test by real container")
    report["test_size"] = table(
        test, lambda r: (r["fmt"], "square" if r["square"] else
                         ("w500" if r["width"] == 500 else "other")),
        "test by format and width-500 batch")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
