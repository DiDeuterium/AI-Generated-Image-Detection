"""Pixel-only statistics for comparing detail cues across processing histories."""
import torch
from torch.nn import functional as F


def pool_features(features):
    return torch.cat((features.mean(dim=1), features.std(dim=1, correction=0)), dim=-1)


def channel_correlation(first, second, dims=(-2, -1)):
    product = (first * second).mean(dim=dims)
    energy = (first.square().mean(dim=dims) * second.square().mean(dim=dims)).sqrt()
    return product / energy.clamp_min((1 / 255) ** 2)


def luma_and_chroma(views):
    r, g, b = (views.float() / 255).unbind(dim=2)
    y = .299 * r + .587 * g + .114 * b
    return y, b - y, r - y


def chroma_detail(views):
    """Relative chroma energy and luminance coupling at one- and two-pixel lags."""
    planes = luma_and_chroma(views)
    features = []
    floor = (1 / 255) ** 2
    for lag in (1, 2):
        by_axis = []
        for x in (planes, tuple(p.transpose(-2, -1) for p in planes)):
            y, cb, cr = (p[..., lag:] - p[..., :-lag] for p in x)
            ey = y.square().mean(dim=(-2, -1))
            ec = .5 * (cb.square().mean(dim=(-2, -1)) + cr.square().mean(dim=(-2, -1)))
            by_axis.append(torch.stack((
                ((ec + floor) / (ey + floor)).log().clamp(-5, 3),
                channel_correlation(y, cb).abs(),
                channel_correlation(y, cr).abs(),
                channel_correlation(cb, cr).abs(),
            ), dim=-1))
        features.append(.5 * (by_axis[0] + by_axis[1]))
    return torch.cat(features, dim=-1)


def residual_shape(views):
    """Normalized residual correlations and distribution shape. No fixed grid phase."""
    y, _, _ = luma_and_chroma(views)
    shape = y.shape
    y = y.flatten(0, 1).unsqueeze(1)
    d = (y - F.avg_pool2d(y, 3, stride=1, padding=1, count_include_pad=False))[:, 0, 1:-1, 1:-1]
    d = d - d.mean(dim=(-2, -1), keepdim=True)
    energy = d.square().mean(dim=(-2, -1), keepdim=True)
    normalized = d / (energy + (1 / 255) ** 2).sqrt()
    tail = (normalized.abs() > 2.).float().mean(dim=(-2, -1))
    concentration = normalized.abs().mean(dim=(-2, -1))
    correlations = []
    for lag in (1, 2, 3, 4):
        across = channel_correlation(d[..., :, :-lag], d[..., :, lag:])
        down = channel_correlation(d[..., :-lag, :], d[..., lag:, :])
        correlations.extend((.5 * (across + down), (across - down).abs()))
    return torch.stack((*correlations, concentration, tail), dim=-1).reshape(*shape[:2], -1)
