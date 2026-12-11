"""Compare the three ordinary augmentation paths and the specialist recipe."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPECIALIST = HERE.parent / "transfer151_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("processing_specialist", SPECIALIST)
specialist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(specialist)
patch, wave, runner, core = specialist.patch, specialist.wave, specialist.runner, specialist.core
ORDINARY = specialist.base.Training
# The original loader expects resize-then-JPEG, original, and random order.
P = (.8, .1, .1)
ARMS = {
    "ordinary": ("complete ordinary augmentation", P, False, False),
    "no_main_chain": ("drop resize-then-JPEG", (0., .5, .5), False, False),
    "no_original": ("drop original images", (8 / 9, 0., 1 / 9), False, False),
    "no_random_order": ("drop random resize and JPEG order", (8 / 9, 1 / 9, 0.), False, False),
    "shared_resize": ("add shared-size processing for 3 pairs", P, True, False),
    "full_specialist": ("shared-size processing and cross-processing ranking", P, True, True),
}


class Training(specialist.CrossProcessingTraining):
    def __getitem__(self, index):
        if ARMS[self.arm][2]:
            return super().__getitem__(index)
        return ORDINARY.__getitem__(self, index)


def build(arm):
    runner.F = SimpleNamespace(cross_entropy=specialist.loss if ARMS[arm][3] else patch.loss)
    return patch.build(patch.ARM)


def check():
    torch.set_num_threads(2)
    inputs = torch.randint(0, 256, (8, 4, 3, 128, 128), dtype=torch.uint8)
    labels = torch.arange(2).repeat(4)
    for arm in ("ordinary", "full_specialist"):
        model = build(arm)
        loss = runner.F.cross_entropy(model(inputs), labels)
        loss.backward()
        assert loss.isfinite() and model.evidence_head[-1].weight.grad.isfinite().all()
    for _, probabilities, use_shared, use_ranking in ARMS.values():
        assert np.isclose(sum(probabilities), 1.) and (use_shared or not use_ranking)


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        assert runner.CONFIG["batch_images"] == 32
        for arm, (_, probabilities, _, _) in ARMS.items():
            runner.CONFIG["arms"][arm] = {**specialist.base.AUGMENTATION, "branch": probabilities}
        runner.PairedTraining = Training

    def plan():
        record = original_plan()
        record["augmentation"].pop("probabilities")
        record["ordinary_path_order"] = ["resize_then_jpeg", "original", "random_resize_and_jpeg"]
        record["matched_comparisons"] = {
            arm: {"ordinary_probabilities": list(probabilities),
                  "shared_resize_pairs_per_batch": specialist.STRONG_PAIRS if use_shared else 0,
                  "cross_processing_ranking_weight": specialist.CROSS_WEIGHT if use_ranking else 0.}
            for arm, (_, probabilities, use_shared, use_ranking) in ARMS.items()
        }
        record["shared_resize"] = {"side_bounds_exclusive_upper": list(specialist.SIDE_RANGE),
                                   "quality_bounds_exclusive_upper": list(specialist.QUALITY_RANGE)}
        record["base_objective"] = {"image_margin": patch.rank.MARGIN, "image_weight": patch.rank.RANK_WEIGHT,
                                    "patch_margin": patch.PATCH_MARGIN, "patch_weight": patch.PATCH_WEIGHT}
        for source in (SPECIALIST, specialist.PARENT, patch.RANK, patch.rank.PARENT):
            record["source_sha256"][str(source.relative_to(runner.REPO))] = core.digest(source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS={k: v[0] for k, v in ARMS.items()},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
