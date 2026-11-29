"""Fingerprint the JPEG encoder behind each image: Huffman tables and APP markers."""
import argparse
import csv
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "dataset"


def segments(raw):
    """Yield (marker, payload) for every marker segment before the scan."""
    i = 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            break
        marker = raw[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xDA:
            yield marker, b""
            break
        length = int.from_bytes(raw[i + 2:i + 4], "big")
        yield marker, raw[i + 4:i + 2 + length]
        i += 2 + length


def fingerprint(job):
    path_str, group = job
    path = Path(path_str)
    rec = {"image_id": path.name, "group": group}
    raw = path.read_bytes()
    if raw[:2] != b"\xff\xd8":
        rec.update(kind="non-jpeg")
        return rec
    sof, dht, dqt, app, jfif = [], [], [], [], ""
    restart = 0
    for marker, payload in segments(raw):
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            sof.append(hex(marker))
        elif marker == 0xC4:
            dht.append(payload)
        elif marker == 0xDB:
            dqt.append(payload)
        elif marker == 0xDD:
            restart = int.from_bytes(payload[:2], "big")
        elif 0xE0 <= marker <= 0xEF:
            app.append(hex(marker))
            if marker == 0xE0 and payload[:5] == b"JFIF\x00":
                major, minor, units = payload[5], payload[6], payload[7]
                dx = int.from_bytes(payload[8:10], "big")
                dy = int.from_bytes(payload[10:12], "big")
                jfif = f"{major}.{minor}/{units}/{dx}x{dy}"
    rec.update(kind="jpeg", sof=",".join(sorted(sof)),
               huff=hashlib.sha256(b"".join(dht)).hexdigest()[:10],
               dqt=hashlib.sha256(b"".join(dqt)).hexdigest()[:10],
               app=",".join(sorted(set(app))), jfif=jfif, restart=restart)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    jobs = []
    for label, folder in (("real", "train/0_real"), ("fake", "train/1_fake"), ("test", "test")):
        paths = sorted((DATASET / folder).iterdir())
        if args.limit:
            paths = paths[:: max(1, len(paths) // args.limit)][: args.limit]
        jobs += [(str(p), label) for p in paths]
    with ProcessPoolExecutor(max_workers=24) as pool:
        rows = list(pool.map(fingerprint, jobs, chunksize=16))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    for group in ("real", "fake", "test"):
        sub = [r for r in rows if r["group"] == group and r.get("kind") == "jpeg"]
        print(f"\n{group}: {len(sub)} JPEG")
        print("  huffman:", Counter(r["huff"] for r in sub).most_common(6))
        print("  jfif   :", Counter(r["jfif"] for r in sub).most_common(6))
        print("  sof    :", Counter(r["sof"] for r in sub).most_common(4))
        print("  app    :", Counter(r["app"] for r in sub).most_common(6))
        print("  restart:", Counter(r["restart"] for r in sub).most_common(4))


if __name__ == "__main__":
    main()
