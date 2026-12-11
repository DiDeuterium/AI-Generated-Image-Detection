"""Archive validation scores from the existing ensemble on common development views."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "transfer73_20261205" / "experiment.py"
spec = importlib.util.spec_from_file_location("replay_ensemble", BASE)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
core, train, shared = replay.core, replay.train, replay.shared
BaselineViews = shared.Views
PROFILES = ("native", "gap1", "gap2", "gap3", "codec_bridge", "shared")


class Evaluation(BaselineViews):
    def __getitem__(self, index):
        if self.profile != "shared":
            return super().__getitem__(index)
        row = self.rows[index]
        image = core.open_rgb(row)
        rng = np.random.default_rng(core.seed_int("shared-texture-conditions-v1", row["image_id"]))
        side = int(rng.integers(300, 513))
        quality = int(rng.integers(69, 84))
        return core.patches(train.chain(image, side, quality), grid_points=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    plan, locks, bundles = replay.inputs()
    assert plan == shared.read(replay.P / "plan.json")
    lock = shared.read(replay.P / "lock.json")
    assert lock["plan_sha256"] == core.digest(replay.P / "plan.json")
    assert lock["test_accessed"] is False
    bundles[replay.ANCHOR] = replay.R66 / "protocol" / "average.pt"
    models = {}
    for name, checkpoint in bundles.items():
        assert core.digest(checkpoint) == plan["models"][name]["sha256"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = train.build(replay.ANCHOR).to(device)
        model.load_state_dict(state if name == replay.ANCHOR else state["weights"])
        models[name] = model.eval()

    manifest = core.manifest(train.CORE_DIR / "protocol")
    assert all(row["path"].startswith("dataset-new/dataset/train/") for row in manifest)
    shared.Views = Evaluation
    out = HERE / "development_scores"
    out.mkdir(exist_ok=True)
    for role, count in (("select", 800), ("calibrate", 400), ("review", 400)):
        rows = [r for r in manifest if r["role"] == role]
        assert len(rows) == count
        for profile in PROFILES:
            target = out / f"{role}-{profile}.csv"
            if target.exists():
                continue
            _, fused = replay.scores(models, locks, rows, profile, device, args.workers)
            labels = [r["label"] for r in rows]
            core.write_csv(target, [dict(image_id=r["image_id"], label=r["label"], score=float(value))
                                    for r, value in zip(rows, fused, strict=True)])
            accuracy = core.metrics(labels, fused, lock["thresholds"]["primary"])
            print(role, profile, accuracy["accuracy"], accuracy["auroc"], flush=True)


if __name__ == "__main__":
    main()
