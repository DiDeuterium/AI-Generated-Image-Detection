"""Native-scale block residual channels and class-balanced tail loss."""
import torch
from torch.nn import functional as F


def block_difference(pixels, size):
    means = F.avg_pool2d(pixels, kernel_size=size, stride=size)
    return pixels - means.repeat_interleave(size, -2).repeat_interleave(size, -1)


def neighborhood_channels(views, previous):
    pixels = views.flatten(0, 1).float() / 255
    fine = block_difference(pixels, 2)
    coarse = block_difference(pixels, 4)
    # Fill the two RGB-width groups that were always zero in the original
    # single-codec input, preserving all actively used channels.
    return torch.cat((previous[:, :6], 6 * fine, previous[:, 9:12],
                      6 * coarse, previous[:, 15:]), dim=1)


def hard_tail_loss(logits, labels, tail_weight):
    losses = F.cross_entropy(logits, labels, reduction='none').reshape(-1, 2)
    if tail_weight == 0:
        return losses.mean()
    count = max(1, losses.shape[0] // 4)
    tail = losses.topk(count, dim=0, sorted=False).values.mean()
    return losses.mean().lerp(tail, tail_weight)
