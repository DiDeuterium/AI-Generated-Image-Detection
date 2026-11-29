"""Local residual moments summarized separately by tile contrast."""
import torch
from torch import nn
from torch.nn import functional as F


def tiles(plane):
    return plane.unfold(-2, 16, 16).unfold(-2, 16, 16).flatten(2, 3)


def correlation(first, second):
    average = (first * second).mean(dim=(-2, -1))
    rms_product = (first.square().mean(dim=(-2, -1)) * second.square().mean(dim=(-2, -1))).sqrt()
    return average / rms_product.clamp_min((1 / 255) ** 2)


def contrast_conditioned_moments(views):
    pixels = views.flatten(0, 1).float() / 255
    red, green, blue = pixels.split(1, dim=1)
    gray = .299 * red + .587 * green + .114 * blue
    low = F.avg_pool2d(gray, 5, stride=1, padding=2, count_include_pad=False)
    contrast = tiles(low)[:, 0].var(dim=(-2, -1), correction=0)
    planes = torch.cat((gray, blue - gray, red - gray), dim=1)
    smooth = F.avg_pool2d(planes, 3, stride=1, padding=1, count_include_pad=False)
    residuals = tiles(planes - smooth)
    y, cb, cr = residuals.unbind(dim=1)
    ymin = (1 / 255) ** 2
    y2 = y.square().mean(dim=(-2, -1))
    chroma2 = .5 * (cb.square() + cr.square()).mean(dim=(-2, -1))
    horizontal = correlation(y[..., :, :-1], y[..., :, 1:])
    vertical = correlation(y[..., :-1, :], y[..., 1:, :])
    diagonal1 = correlation(y[..., :-1, :-1], y[..., 1:, 1:])
    diagonal2 = correlation(y[..., :-1, 1:], y[..., 1:, :-1])
    per_tile = torch.stack((
        .5 * (y2 + ymin).log(),
        ((chroma2 + ymin) / (y2 + ymin)).log().clamp(-5, 3),
        .5 * (horizontal + vertical), (horizontal - vertical).abs(),
        .5 * (diagonal1 + diagonal2),
        correlation(cb, cr),
        .5 * (correlation(y, cb).abs() + correlation(y, cr).abs()),
        y.abs().mean(dim=(-2, -1)) / (y2 + ymin).sqrt(),
    ), dim=-1)
    order = contrast.argsort(dim=-1, stable=True)
    ordered = per_tile.gather(1, order[..., None].expand_as(per_tile))
    patch_moments = ordered.unflatten(1, (4, 16)).mean(dim=2).flatten(1)
    by_image = patch_moments.unflatten(0, views.shape[:2])
    return torch.cat((by_image.mean(dim=1), by_image.std(dim=1, correction=0)), dim=-1)


class NoiseCorrection(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(64), nn.Linear(64, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)
