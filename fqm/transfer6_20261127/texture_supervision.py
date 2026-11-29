"""Predict pre-processing luminance texture during training only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def residual_autocorrelation(luma):
    """Use the target definition from fqm/self_supervised_texture_base.py."""
    residual = luma[1:-1, 1:-1] - .25 * (
        luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:]
    )
    residual -= residual.mean()

    def correlation(first, second):
        energy = np.sqrt(np.square(first).mean() * np.square(second).mean())
        return (first * second).mean() / max(float(energy), 1.0)

    return [
        .5 * (correlation(residual[:, :-lag], residual[:, lag:])
              + correlation(residual[:-lag], residual[lag:]))
        for lag in (1, 2)
    ]


def native_targets(image, processed_size, positions, flip_x, flip_y):
    width, height = processed_size
    source = np.asarray(image.convert('L'), dtype=np.float32)
    source = source[:, ::-1] if flip_x else source
    source = source[::-1] if flip_y else source
    targets = np.empty((len(positions), 2), dtype=np.float32)
    # Map pixel edges in the processed crop to the matching native region.
    for index, (y, x) in enumerate(positions):
        left = x * image.width // width
        top = y * image.height // height
        right = ((x + 128) * image.width + width - 1) // width
        bottom = ((y + 128) * image.height + height - 1) // height
        targets[index] = residual_autocorrelation(source[top:bottom, left:right])
    return targets


def build_auxiliary_head(model, device, config, objective):
    parameters = list(model.parameters())
    if objective == 'cross_entropy':
        return None, parameters
    assert objective == 'texture_aux'
    # Keep the backbone and classifier RNG stream identical to the control.
    width = model.attention.in_features
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'] + 1)
        head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2)).to(device)
    return head, parameters + list(head.parameters())


def train_forward(model, head, batch, config, device):
    pixels, targets, active = batch
    inputs = pixels.flatten(0, 1).to(device, non_blocking=True)
    labels = torch.arange(2, device=device).repeat(len(pixels))
    if head is None:
        logits = model(inputs)
        return logits, labels, F.cross_entropy(logits, labels), logits.new_zeros(())
    embeddings = model.embeddings(inputs)
    logits = model.classify(embeddings)
    errors = F.smooth_l1_loss(
        head(embeddings), targets.flatten(0, 1).to(device, non_blocking=True), reduction='none'
    ).mean(dim=(1, 2))
    mask = active.flatten().to(device, non_blocking=True)
    texture_loss = (errors * mask).sum() / mask.sum().clamp_min(1)
    loss = F.cross_entropy(logits, labels) + config['objective']['auxiliary_weight'] * texture_loss
    return logits, labels, loss, texture_loss


def check_auxiliary(head, batch, loss):
    assert batch[2].any() and float(loss.detach()) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
