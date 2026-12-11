"""Train three controlled variants of the native-scale texture detector."""

import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
BASE = HERE.parent / "network_ablation" / "experiment.py"
spec = importlib.util.spec_from_file_location("texture_network_ablation", BASE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
ablation, runner, core = base.ablation, base.runner, base.core

ARMS = {
    "phase_downsample": "preserve all four spatial phases at the first downsampling",
    "mixed_resize": "replace 35 percentage points of the main JPEG path by resize only",
    "shared_processing": "apply the same size and codec to each real/generated pair in 25% of training",
}
MIXED_REPLACEMENT = {"mixed_resize": 0.35 / 0.8, "shared_processing": 0.25 / 0.8}
SHARED_SIZE = (300, 512)


class PhaseDownsampling(nn.Module):
    """Learn to combine four phases; initialize with the old sampling rule."""

    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels * 4, channels, 1, bias=False)
        with torch.no_grad():
            self.project.weight.zero_()
            index = torch.arange(channels)
            self.project.weight[index, 4 * index, 0, 0] = 1

    def forward(self, features):
        phases = torch.nn.functional.pixel_unshuffle(features, 2)
        return self.project(phases)


def build(arm, objective="patch_evidence", detail="chroma", backbone="delayed_stride"):
    model = base.build("full", objective, detail, backbone)
    if arm == "phase_downsample":
        blocks = list(model.features.children())
        blocks[1].downsample_after = False
        with torch.random.fork_rng(devices=[]):
            reducer = PhaseDownsampling(24)
        model.features = nn.Sequential(*blocks[:2], reducer, *blocks[2:])
    return model


class Training(base.Training):
    def __getitem__(self, index):
        if self.arm not in MIXED_REPLACEMENT:
            return super().__getitem__(index)
        base_seed = core.seed_int("train-processing-v2", runner.CONFIG["seed"], self.epoch, index)
        original = np.random.default_rng(base_seed)
        branch = original.choice(("group_chain", "light", "legacy"), p=base.AUGMENTATION["branch"])
        replacement = np.random.default_rng(core.seed_int("processing-variant-v1", base_seed))
        if branch != "group_chain" or replacement.random() >= MIXED_REPLACEMENT[self.arm]:
            return super().__getitem__(index)

        quality = int(original.integers(*base.AUGMENTATION["quality"]))
        shared = self.arm == "shared_processing"
        if shared:
            side = int(replacement.integers(SHARED_SIZE[0], SHARED_SIZE[1] + 1))
        crop_seed = core.seed_int("crop-v1", self.epoch, index)
        pair = []
        for label, order in enumerate(self.orders):
            row = self.groups[label][order[index]]
            image = core.open_rgb(row)
            if shared:
                changed = runner.chain(image, side, quality)
            else:
                per_image_side = runner.group_side(row, quality, self.epoch, index, 0)
                changed = image.resize((per_image_side, per_image_side), runner.LANCZOS)
                changed = changed.resize((512, 512), runner.LANCZOS)
            pair.append(core.patches(changed, seed=crop_seed, count=runner.CONFIG["patches_per_image"]))
        return np.stack(pair)


def plan():
    record = base.plan()
    record.update({
        "arms": ARMS,
        "replacement_given_main_branch": MIXED_REPLACEMENT,
        "shared_side_inclusive": list(SHARED_SIZE),
        "baseline_protocol_sha256": core.digest(BASE.parent / "protocol" / "plan.json"),
    })
    for path in (Path(__file__), HERE / "job.sbatch", BASE):
        record["source_sha256"][str(path.relative_to(runner.REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def configure():
    base.configure()
    ablation.P = runner.PROTOCOL = PROTOCOL
    ablation.ARMS = runner.ARMS = tuple(ARMS)
    ablation.METHODS = ARMS
    runner.SEEDS = dict.fromkeys(ARMS, 42)
    runner.CONFIG["arms"] = dict.fromkeys(ARMS, base.AUGMENTATION)
    runner.PairedTraining = Training
    runner.build = build


@torch.no_grad()
def check_initialization():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    baseline = base.build("full").eval()
    torch.manual_seed(42)
    variant = build("phase_downsample").eval()
    patches = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    torch.testing.assert_close(variant(patches), baseline(patches), rtol=1e-4, atol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "smoke", "train", "evaluate"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    configure()
    if args.stage == "freeze":
        check_initialization()
        PROTOCOL.mkdir(exist_ok=True)
        ablation.create_json(PROTOCOL / "plan.json", plan())
        return
    if args.arm is None:
        parser.error(f"{args.stage} requires an arm")
    assert ablation.read_json(PROTOCOL / "plan.json") == plan()
    if args.stage == "evaluate":
        ablation.evaluate(args.arm, args.workers)
    else:
        runner.train(args.arm, args.workers, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
