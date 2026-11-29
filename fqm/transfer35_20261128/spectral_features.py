"""Learn from the direction-dependent spectrum after subtracting radial power."""
import torch
from torch import nn
from torch.nn import functional as F


class SpectrumCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        side = 128
        yy = torch.fft.fftfreq(side) * side
        xx = torch.fft.rfftfreq(side) * side
        radius = (yy[:, None].square() + xx[None, :].square()).sqrt()
        bands = (radius / 3).floor().long()
        membership = F.one_hot(bands.flatten()).float()
        self.register_buffer('assignment', bands.flatten(), persistent=False)
        self.register_buffer('radial_average', membership / membership.sum(dim=0).clamp_min(1),
                             persistent=False)
        self.register_buffer('keep', (radius >= 4).float(), persistent=False)
        taper = torch.hann_window(side, periodic=False)
        self.register_buffer('taper', taper[:, None] * taper[None, :], persistent=False)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2, bias=False), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(4, 32), nn.GELU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def field(self, patches):
        r, g, b = (patches.flatten(0, 1).float() / 255).unbind(dim=1)
        y = .299 * r + .587 * g + .114 * b
        planes = torch.stack((y, b - y, r - y), dim=1)
        center = (planes * self.taper).sum(dim=(-2, -1), keepdim=True) / self.taper.sum()
        coefficients = torch.fft.rfft2((planes - center) * self.taper, norm='ortho')
        power = coefficients.real.square() + coefficients.imag.square()
        log_power = (power + (1 / 255) ** 2).log()
        flattened = log_power.flatten(-2)
        radial = flattened @ self.radial_average
        residual = flattened - radial.index_select(-1, self.assignment)
        centered = residual.unflatten(-1, log_power.shape[-2:]) * self.keep
        return torch.fft.fftshift(centered, dim=(-2,)).clamp(-8., 8.)

    def forward(self, patches):
        field = self.field(patches)
        mapped = self.encoder(field).flatten(-2)
        moments = torch.cat((mapped.mean(dim=-1), mapped.std(dim=-1, correction=0)), dim=-1)
        by_image = moments.unflatten(0, patches.shape[:2])
        image_features = torch.cat((by_image.mean(dim=1), by_image.std(dim=1, correction=0)), dim=-1)
        return self.head(image_features).squeeze(-1)
