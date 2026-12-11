"""Compare strongly processed examples with ordinary opposite-class training images."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "transfer144_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("spatial_ranking", PARENT)
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)
wave, runner, core, base = patch.wave, patch.runner, patch.core, patch.wave.base
ARM = "cross_processing_patch_ranking"
STRONG_PAIRS = 3
SIDE_RANGE = (368, 401)
QUALITY_RANGE = (72, 86)
CROSS_WEIGHT = .10


class CrossProcessingTraining(base.Training):
    def __getitem__(self, index):
        pairs_per_batch = runner.CONFIG["batch_images"] // 2
        if index % pairs_per_batch >= STRONG_PAIRS:
            return super().__getitem__(index)
        seed = core.seed_int("cross-processing-rank-v1", runner.CONFIG["seed"], self.epoch, index)
        rng = np.random.default_rng(seed)
        side, quality = int(rng.integers(*SIDE_RANGE)), int(rng.integers(*QUALITY_RANGE))
        crop_seed = core.seed_int("crop-v1", self.epoch, index)
        pair = []
        for label, order in enumerate(self.orders):
            row = self.groups[label][order[index]]
            image = runner.chain(core.open_rgb(row), side, quality)
            pair.append(core.patches(image, seed=crop_seed, count=runner.CONFIG["patches_per_image"]))
        return np.stack(pair)


def build(arm):
    assert arm == ARM
    return patch.build(patch.ARM)


def loss(logits, labels):
    margin = (logits[:, 1] - logits[:, 0]).unflatten(0, (-1, 2))
    real, generated = margin.unbind(1)
    strong_generated = generated[:STRONG_PAIRS, None] - real[None, STRONG_PAIRS:]
    strong_real = generated[STRONG_PAIRS:, None] - real[None, :STRONG_PAIRS]
    cross = .5 * (F.softplus(.5 - strong_generated).mean() + F.softplus(.5 - strong_real).mean())
    return patch.loss(logits, labels) + CROSS_WEIGHT * cross


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        assert runner.CONFIG["batch_images"] == 32
        runner.PairedTraining = CrossProcessingTraining
        runner.F = SimpleNamespace(cross_entropy=loss)

    def plan():
        record = original_plan()
        record["cross_processing"] = {"strong_pairs_per_batch": STRONG_PAIRS, "side_bounds": list(SIDE_RANGE),
                                      "quality_bounds": list(QUALITY_RANGE), "weight": CROSS_WEIGHT}
        for source in (PARENT, patch.RANK, patch.rank.PARENT):
            record["source_sha256"][str(source.relative_to(runner.REPO))] = core.digest(source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol",
                         ARMS={ARM: "cross-processing comparisons with patch ranking"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=patch.check, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
