"""Spatially resolved color and luminance detail at one- and two-pixel lags."""

import torch
from torch.nn import functional as F


def chroma_maps(pixels, lag):
    """Return three bounded 9x9 local moment maps for a batch of RGB patches."""
    r, g, b = pixels.unbind(dim=1)
    y = .299 * r + .587 * g + .114 * b
    planes = torch.stack((y, b - y, r - y), dim=1)
    horizontal = F.pad(planes[..., lag:] - planes[..., :-lag], (0, lag, 0, 0), mode='replicate')
    vertical = F.pad(planes[..., lag:, :] - planes[..., :-lag, :], (0, 0, 0, lag), mode='replicate')
    yx, bx, rx = horizontal.unbind(dim=1)
    yy, by, ry = vertical.unbind(dim=1)
    moments = torch.stack((
        yx.square() + yy.square(), bx.square() + by.square(), rx.square() + ry.square(),
        yx * bx + yy * by, yx * rx + yy * ry,
    ), dim=1) * .5
    local = F.avg_pool2d(moments, 9, stride=1, padding=4, count_include_pad=False)
    ey, eb, er, yb, yr = local.unbind(dim=1)
    floor = (1 / 255) ** 2
    relative_energy = ((.5 * (eb + er) + floor) / (ey + floor)).log().clamp(-5, 3) / 5
    blue_coupling = yb.abs() / (ey * eb).sqrt().clamp_min(floor)
    red_coupling = yr.abs() / (ey * er).sqrt().clamp_min(floor)
    return torch.stack((relative_energy, blue_coupling.clamp_max(1), red_coupling.clamp_max(1)), dim=1)


def map_dispersion(views):
    """Diagnose image-local variation apart from the existing crop-wide means."""
    pixels = views.flatten(0, 1).float() / 255
    moments = [chroma_maps(pixels, lag).std(dim=(-2, -1), correction=0) for lag in (1, 2)]
    return torch.cat(moments, dim=-1).reshape(*views.shape[:2], -1)
