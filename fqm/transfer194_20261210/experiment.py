"""Add local Fourier triad phase coupling to scratch patch ranking."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "transfer144_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("native_ranker", PARENT)
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)
wave, core, runner = patch.wave, patch.core, patch.runner
ARM = "local_bispectral_phase"
SIZE = 16
STEP = 12
FLOOR = .015
FREQUENCIES = ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2),
               (2, -1), (1, -2), (3, 0), (0, 3), (2, 2), (2, -2), (3, 1), (1, 3))
PAIRS = tuple((a, b) for i, a in enumerate(FREQUENCIES) for b in FREQUENCIES[i:]
              if max(abs(a[0] + b[0]), abs(a[1] + b[1])) <= SIZE // 2 - 1)
BOUND = 1.5


class BispectralTexture(patch.PatchRankTexture):
    def __init__(self):
        super().__init__()
        window = torch.hann_window(SIZE, periodic=False)
        self.register_buffer("window", torch.outer(window, window))
        left = torch.tensor([a for a, _ in PAIRS])
        right = torch.tensor([b for _, b in PAIRS])
        self.register_buffer("left", left)
        self.register_buffer("right", right)
        self.register_buffer("total", left + right)
        width = 2 * 3 * 4 * len(PAIRS)
        with torch.random.fork_rng(devices=[]):
            self.coupling = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(),
                                          nn.Linear(64, 1, bias=False))
        nn.init.zeros_(self.coupling[-1].weight)

    @torch.no_grad()
    def statistics(self, views):
        r, g, b = (views.flatten(0, 1).float() / 255).unbind(1)
        colors = torch.stack((.299 * r + .587 * g + .114 * b, r - g, b - g), dim=1)
        mean = F.avg_pool2d(colors, 3, stride=1, padding=1, count_include_pad=False)
        residual = colors - mean
        blocks = residual.unfold(2, SIZE, STEP).unfold(3, SIZE, STEP)
        blocks = blocks - blocks.mean(dim=(-1, -2), keepdim=True)
        fourier = torch.fft.fft2(blocks * self.window, norm="ortho")
        phase = fourier / (fourier.abs() + FLOOR)
        a = phase[..., self.left[:, 0], self.left[:, 1]]
        b = phase[..., self.right[:, 0], self.right[:, 1]]
        c = phase[..., self.total[:, 0], self.total[:, 1]]
        product = a * b * c.conj()
        pooled = product.mean((2, 3))
        aggregate = torch.cat((pooled.real, pooled.abs(), product.abs().mean((2, 3)),
                               product.real.std((2, 3), correction=0)), dim=2)
        return aggregate.flatten(1)

    def forward(self, views):
        logits = super().forward(views)
        local = self.statistics(views).unflatten(0, views.shape[:2])
        summary = torch.cat((local.mean(1), local.std(1, correction=0)), dim=1)
        correction = BOUND * self.coupling(summary).tanh()
        return logits + .5 * torch.cat((-correction, correction), dim=1)


def build(arm):
    assert arm == ARM
    patch.MODEL = BispectralTexture()
    return patch.MODEL


def check():
    torch.set_num_threads(2)
    model = build(ARM)
    x = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
    assert torch.count_nonzero(model.statistics(torch.zeros_like(x))) == 0
    value = patch.loss(model(x), torch.tensor([0, 1]))
    value.backward()
    assert model.coupling[-1].weight.grad.abs().max() > 0
    assert model.eval()(x).isfinite().all()


def main():
    original_configure, original_plan = wave.configure, wave.plan

    def configure():
        original_configure()
        runner.F = SimpleNamespace(cross_entropy=patch.loss)

    def plan():
        record = original_plan()
        record["local_bispectral_phase"] = {
            "window": SIZE, "stride": STEP, "phase_amplitude_floor": FLOOR,
            "frequency_pairs": [[list(a), list(b)] for a, b in PAIRS],
            "channels": "luminance and two chroma differences",
            "operation": "multiply normalized complex coefficients at a and b with the conjugate at a+b",
            "reference": "https://www.mathnet.ru/php/archive.phtml?jrnid=ssi&option_lang=eng&paperid=881&wshow=paper",
        }
        for source in (PARENT, patch.RANK, patch.rank.PARENT):
            record["source_sha256"][str(source.relative_to(runner.REPO))] = core.digest(source)
        return record

    wave.__dict__.update(HERE=HERE, PROTOCOL=HERE / "protocol", ARMS={ARM: "local bispectral phase"},
                         MIXED_REPLACEMENT={}, configure=configure, plan=plan, build=build,
                         check_initialization=check, __file__=str(Path(__file__)))
    wave.main()


if __name__ == "__main__":
    main()
