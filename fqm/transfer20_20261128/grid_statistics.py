"""Pixel-gradient periodicity summarized over unknown crop phases."""

import torch


def axis_statistics(profile):
    # Keep 120 of 127 adjacent differences for equal counts in all eight phases.
    profile = profile[..., 3:123]
    scale = profile.mean(dim=-1, keepdim=True).clamp_min(1 / 255)
    by_eight = profile.unflatten(-1, (-1, 8)).mean(dim=-2) / scale
    by_two = by_eight.unflatten(-1, (-1, 2)).mean(dim=-2)
    return torch.stack((
        by_two.amax(dim=-1) - by_two.amin(dim=-1),
        by_eight.amax(dim=-1) - by_eight.mean(dim=-1),
        by_eight.std(dim=-1, correction=0),
    ), dim=-1)


def patch_grid_statistics(views):
    """Summarize the period-2 and period-8 gradient profiles of the RGB crops."""
    pixels = views.float() / 255
    gray = .299 * pixels[..., 0, :, :] + .587 * pixels[..., 1, :, :] + .114 * pixels[..., 2, :, :]
    horizontal = axis_statistics(gray.diff(dim=-1).abs().mean(dim=-2))
    vertical = axis_statistics(gray.diff(dim=-2).abs().mean(dim=-1))
    return torch.log1p(16 * torch.cat((
        (horizontal + vertical) * .5, (horizontal - vertical).abs(),
    ), dim=-1))


def pool_grid_statistics(features):
    return torch.cat((features.mean(dim=1), features.std(dim=1, correction=0)), dim=-1)
