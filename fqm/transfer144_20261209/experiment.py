"""Apply paired ranking to both image scores and patch evidence."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RANK = HERE.parent / "transfer134_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("image_ranking", RANK)
rank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank)
wave, core, runner = rank.wave, rank.core, rank.runner
ARM = "image_and_patch_ranking"
PATCH_WEIGHT = .08
PATCH_MARGIN = .50
MODEL = None


class PatchRankTexture(rank.stem.ResidualTexture):
    def __init__(self):
        super().__init__()
        self.patch_scores = None
        self.evidence_head.register_forward_hook(self.capture_patches)

    def capture_patches(self, layer, features, prediction):
        self.patch_scores = prediction.squeeze(-1) if self.training else None


def build(arm):
    global MODEL
    assert arm == ARM
    MODEL = PatchRankTexture()
    return MODEL


def loss(logits, labels):
    evidence, MODEL.patch_scores = MODEL.patch_scores, None
    ordered = evidence.unflatten(0, (-1, 2))
    patch_ranking = F.softplus(PATCH_MARGIN - (ordered[:, 1] - ordered[:, 0])).mean()
    return rank.ranking_loss(logits, labels) + PATCH_WEIGHT * patch_ranking


def check():
    torch.set_num_threads(2)
    model = build(ARM)
    x = torch.randint(0, 256, (4, 4, 3, 128, 128), dtype=torch.uint8)
    logits = model(x)
    assert model.patch_scores.shape == (4, 4)
    objective = loss(logits, torch.tensor([0, 1, 0, 1]))
    objective.backward()
    assert model.evidence_head[-1].weight.grad.abs().max() > 0
    assert model.eval()(x).isfinite().all() and model.patch_scores is None


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        runner.F = SimpleNamespace(cross_entropy=loss)

    def plan():
        record = original_plan()
        record["rank_loss"] = {"image_margin": rank.MARGIN, "image_weight": rank.RANK_WEIGHT,
                               "patch_margin": PATCH_MARGIN, "patch_weight": PATCH_WEIGHT,
                               "pairs": "same training codec settings and crop position draws"}
        for file in (RANK, rank.PARENT):
            record["source_sha256"][str(file.relative_to(runner.REPO))] = core.digest(file)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS={ARM: "pairwise supervision of patch evidence"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
