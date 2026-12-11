"""Train the expanded stem with a within-pair ranking objective."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "transfer126_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("matched_texture_ranking", PARENT)
stem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stem)
wave, core, runner = stem.wave, stem.wave.core, stem.wave.runner
ARM = "expanded_stem_paired_ranking"
MARGIN = .75
RANK_WEIGHT = .20


def build(arm):
    assert arm == ARM
    return stem.build(stem.ARM)


def ranking_loss(logits, labels):
    # The loader preserves the real/generated order of each processing pair.
    margins = (logits[:, 1] - logits[:, 0]).unflatten(0, (-1, 2))
    generated_advantage = margins[:, 1] - margins[:, 0]
    return F.cross_entropy(logits, labels) + RANK_WEIGHT * F.softplus(MARGIN - generated_advantage).mean()


def check_design():
    stem.check_design()
    labels = torch.tensor([0, 1, 0, 1])
    good = torch.tensor([[1., -1.], [-1., 1.], [1., -1.], [-1., 1.]], requires_grad=True)
    better = ranking_loss(good, labels)
    worse = ranking_loss(-good, labels)
    assert better < worse
    better.backward()
    assert good.grad[:, 1].isfinite().all()


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        runner.F = SimpleNamespace(cross_entropy=ranking_loss)

    def plan():
        record = original_plan()
        record["pair_ranking"] = {"pair_budget": "same augmentation branch and codec setting",
                                   "weight": RANK_WEIGHT, "margin": MARGIN, "initialization": "random"}
        record["source_sha256"][str(PARENT.relative_to(runner.REPO))] = core.digest(PARENT)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS={ARM: "rank paired training images"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check_design, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
