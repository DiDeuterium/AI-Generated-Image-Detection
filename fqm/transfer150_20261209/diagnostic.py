"""Separate resize and compression effects using only the fixed review split."""
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "transfer147_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("locked_rank_models", SOURCE)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
core = replay.core
SIZES = (384, 512, 576)
QUALITIES = (None, 74, 86)


class Samples(Dataset):
    def __init__(self, rows, size, quality):
        self.rows, self.size, self.quality = rows, size, quality

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image = core.open_rgb(self.rows[i])
        resized = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
        if self.quality is not None:
            resized = core.jpeg(resized, self.quality, 2)
        image = resized.resize((512, 512), Image.Resampling.LANCZOS)
        return core.patches(image, grid_points=4)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    device = replay.rank.wave.ablation.use_cuda()
    anchor, patch, threshold, files = replay.models(device)
    patch_lock = replay.shared.read(replay.PATCH_ROOT / "protocol" / replay.rank.ARM / "lock.json")
    rows = [r for r in core.manifest(replay.blend.FAMILY_ROOT) if r["role"] == "review"]
    assert len(rows) == 400 and all(r["path"].startswith("dataset-new/dataset/train/") for r in rows)
    labels = [r["label"] for r in rows]
    quadrants = torch.as_tensor(replay.shared.gap.QUADRANTS, device=device)
    report = {}
    for size in SIZES:
        for quality in QUALITIES:
            keys = f"{size}-{quality}"
            a, p = [], []
            for batch in core.loader(Samples(rows, size, quality), workers=6, batch=12):
                x = batch.to(device)
                grid = anchor(x).float().softmax(1)[:, 1]
                parts = anchor(x[:, quadrants].flatten(0, 1)).float().softmax(1)[:, 1].reshape(len(x), 4)
                a.extend((.5 * (grid + parts.mean(1))).cpu().tolist())
                p.extend(patch(x).float().softmax(1)[:, 1].cpu().tolist())
            report[keys] = {
                "image_rank": core.metrics(labels, np.asarray(a), threshold),
                "patch_rank": core.metrics(labels, np.asarray(p), patch_lock["threshold"]),
            }
            print(keys, report[keys], flush=True)
    replay.shared.create(HERE / "review_diagnostic.json", {"models": files, "test_accessed": False, "conditions": report})


if __name__ == "__main__":
    main()
