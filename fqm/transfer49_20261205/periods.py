"""Phase-independent periodicity of patch gradient energy."""
import math

import torch
from torch import nn


class PeriodCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        positions = torch.arange(120, dtype=torch.float32)
        periods = torch.arange(4., 20.5, .5)
        phase = 2 * math.pi * positions[:, None] / periods[None, :]
        taper = torch.hann_window(len(positions), periodic=False)[:, None]
        self.register_buffer('basis', taper * torch.cat((phase.cos(), phase.sin()), dim=-1) /
                             taper.sum(), persistent=False)
        width = 4 * len(periods)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def spectrum(self, gradient):
        p = gradient[..., 3:123]
        p = (p - p.mean(dim=-1, keepdim=True)) / p.mean(dim=-1, keepdim=True).clamp_min(1 / 255)
        cosine, sine = (p @ self.basis).chunk(2, dim=-1)
        return torch.log1p(16 * torch.sqrt(cosine.square() + sine.square() + 1e-10))

    def forward(self, views):
        red, green, blue = (views.float() / 255).unbind(dim=2)
        y = .299 * red + .587 * green + .114 * blue
        horizontal = self.spectrum(y.diff(dim=-1).abs().mean(dim=-2))
        vertical = self.spectrum(y.diff(dim=-2).abs().mean(dim=-1))
        features = torch.cat(((horizontal + vertical) * .5, (horizontal - vertical).abs()), dim=-1)
        summary = torch.cat((features.mean(dim=1), features.std(dim=1, correction=0)), dim=-1)
        return self.head(summary).squeeze(-1).tanh()
