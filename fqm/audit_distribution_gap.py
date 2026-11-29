"""Measure train/test distribution differences from image headers and pixels.

Only reads the competition images; no labels of the test split are used.
Outputs one row per image plus a JSON summary next to it.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "dataset"

# Standard JPEG luminance table (ITU T.81 Annex K) used to guess a quality level.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.int32).reshape(8, 8)

APP_NAMES = {0xE0: "APP0", 0xE1: "APP1", 0xE2: "APP2", 0xED: "APP13", 0xEE: "APP14"}


def standard_table(quality):
    quality = int(np.clip(quality, 1, 100))
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    table = (STD_LUMA * scale + 50) // 100
    return np.clip(table, 1, 255).astype(np.int32)


QUALITY_TABLES = {q: standard_table(q) for q in range(1, 101)}


def guess_quality(table):
    table = np.asarray(table, dtype=np.int32).reshape(8, 8)
    best = min(QUALITY_TABLES, key=lambda q: int(np.abs(QUALITY_TABLES[q] - table).sum()))
    return best


def jpeg_markers(path):
    raw = path.read_bytes()
    found, i = set(), 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            break
        code = raw[i + 1]
        if code in (0xD8, 0xD9) or 0xD0 <= code <= 0xD7:
            i += 2
            continue
        if code == 0xDA:
            break
        length = int.from_bytes(raw[i + 2:i + 4], "big")
        if 0xE0 <= code <= 0xEF:
            found.add(code)
        i += 2 + length
    return found


def block_ratio(gray, offset=0):
    """Mean |dx| on 8x8 block borders divided by the interior mean."""
    dx = np.abs(np.diff(gray, axis=1))
    cols = np.arange(dx.shape[1]) + offset + 1
    border, inner = cols % 8 == 0, cols % 8 != 0
    if border.sum() < 8 or inner.sum() < 8:
        return float("nan")
    return float(dx[:, border].mean() / (dx[:, inner].mean() + 1e-6))


def parity_ratio(gray):
    """Odd/even column difference ratio; upsampling leaves a 2x grid pattern."""
    dx = np.abs(np.diff(gray, axis=1))
    even, odd = dx[:, 0::2].mean(), dx[:, 1::2].mean()
    return float(max(even, odd) / (min(even, odd) + 1e-6))


def spectrum_stats(gray):
    a = gray - gray.mean()
    p = np.abs(np.fft.rfft2(a)) ** 2
    nyq = float(p[:, -1].mean() / (p.mean() + 1e-12))
    total = p.sum() + 1e-12
    high = float(p[:, p.shape[1] // 2:].sum() / total)
    return nyq, high


def png_header(path):
    """Read IHDR plus the chunk type list; PNG chunks also fingerprint the encoder."""
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return {}
    bits = raw[24]
    colour = raw[25]
    interlace = raw[28]
    types, i = [], 8
    while i + 8 <= len(raw):
        length = int.from_bytes(raw[i:i + 4], "big")
        kind = raw[i + 4:i + 8].decode("latin1")
        types.append(kind)
        i += 12 + length
        if kind == "IEND":
            break
    return {"png_bitdepth": bits, "png_colour": colour, "png_interlace": interlace,
            "png_chunks": ",".join(sorted(set(types))), "png_chunk_count": len(types)}


def features(job):
    path_str, group = job
    path = Path(path_str)
    rec = {"image_id": path.name, "group": group}
    with Image.open(path) as image:
        width, height = image.size
        rec.update(width=width, height=height, fmt=image.format, mode=image.mode,
                   bytes=path.stat().st_size)
        info = image.info
        tables = getattr(image, "quantization", None)
        if tables:
            luma = np.asarray(tables.get(0, []), dtype=np.int32)
            chroma = np.asarray(tables.get(1, []), dtype=np.int32)
            rec["quant_hash"] = hashlib.sha256(
                repr(sorted((k, list(v)) for k, v in tables.items())).encode()).hexdigest()[:12]
            rec["luma_sum"] = int(luma.sum())
            rec["quality"] = guess_quality(luma)
            rec["luma_dc"] = int(luma[0]) if luma.size else -1
            rec["chroma_sum"] = int(chroma.sum()) if chroma.size else -1
            rec["sampling"] = str(JpegImagePlugin.get_sampling(image))
        if image.format == "JPEG":
            rec["markers"] = ",".join(sorted(APP_NAMES.get(c, hex(c)) for c in jpeg_markers(path)))
            rec["progressive"] = bool(info.get("progressive", 0))
        rec["has_icc"] = "icc_profile" in info
        exif = image.getexif() if hasattr(image, "getexif") else {}
        rec["exif_len"] = len(exif) if exif else 0
        rec["software"] = str(exif.get(305, ""))[:40] if exif else ""
        rec["orientation"] = int(exif.get(274, 0)) if exif else 0
        rec["jfif_density"] = str(info.get("jfif_density", ""))
        rec.update(png_header(path) if image.format == "PNG" else {})

        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        # Scale-free view: same physical detail measured after resizing the whole
        # image to a 256 short side, so images of different pixel counts compare.
        if width >= height:
            view_size = (max(1, round(width * 256 / height)), 256)
        else:
            view_size = (256, max(1, round(height * 256 / width)))
        view = np.asarray(image.convert("RGB").resize(view_size, Image.Resampling.BILINEAR),
                          dtype=np.float32)
    h, w = rgb.shape[:2]
    y0 = max(0, (h - 1536) // 2)
    x0 = max(0, (w - 1536) // 2)
    y0, x0 = y0 - y0 % 8, x0 - x0 % 8
    crop = rgb[y0:y0 + 1536, x0:x0 + 1536].astype(np.float32)
    gray = crop @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    rec["laplacian"] = float(np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1]
                                    - gray[2:, 1:-1] - gray[1:-1, :-2]
                                    - gray[1:-1, 2:]).mean() / 255)
    rec["block8"] = block_ratio(gray, x0)
    rec["parity"] = parity_ratio(gray)
    small = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize(
        (256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    sg = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    rec["gray_std"] = float(sg.std())
    vg = view @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    rec["lap_norm"] = float(np.abs(4 * vg[1:-1, 1:-1] - vg[:-2, 1:-1] - vg[2:, 1:-1]
                                   - vg[1:-1, :-2] - vg[1:-1, 2:]).mean() / 255)
    rec["nyq"], rec["high"] = spectrum_stats(sg)
    med = np.median(small, axis=2, keepdims=True)
    sat = (small.max(axis=2) - small.min(axis=2)) / (small.max(axis=2) + 1e-6)
    rec["sat"] = float(sat.mean())
    rec["rgb_mean"] = [round(float(v), 1) for v in small.reshape(-1, 3).mean(0)]
    rec["rgb_std"] = [round(float(v), 1) for v in small.reshape(-1, 3).std(0)]
    rec["clip_low"] = float((small <= 1).mean())
    rec["clip_high"] = float((small >= 254).mean())
    return rec


def collect(output, root):
    jobs = []
    for label, folder in (("real", "train/0_real"), ("fake", "train/1_fake"), ("test", "test")):
        jobs += [(str(p), label) for p in sorted((root / folder).iterdir())]
    with ProcessPoolExecutor(max_workers=24) as pool:
        rows = list(pool.map(features, jobs, chunksize=16))
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    for row in rows:
        fieldnames += [k for k in row if k not in fieldnames]
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="per-image CSV path")
    parser.add_argument("--root", type=Path, default=ROOT / "dataset" / "dataset",
                        help="directory holding train/0_real, train/1_fake and test")
    args = parser.parse_args()
    rows = collect(args.output, args.root)
    print(Counter((r["group"], r["fmt"]) for r in rows))


if __name__ == "__main__":
    main()
