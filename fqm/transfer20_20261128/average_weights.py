"""Build a single model from a training trajectory and refresh its BN buffers."""
from hashlib import sha256

import torch
from torch import nn


def parameter_fingerprint(model):
    result = sha256()
    for name, parameter in model.named_parameters():
        result.update(name.encode() + b'\0')
        result.update(parameter.detach().cpu().numpy().tobytes())
    return result.hexdigest()


@torch.no_grad()
def load_trajectory_parameters(model, states):
    assert states
    model.load_state_dict(states[-1])
    if len(states) == 1:
        return
    for name, parameter in model.named_parameters():
        values = torch.stack([state[name].double() for state in states])
        parameter.copy_(values.mean(dim=0))


@torch.no_grad()
def refresh_bn(model, dataloader, device, batch_limit=None):
    model.eval()
    layers = [layer for layer in model.modules()
              if isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats]
    assert layers
    momenta = [layer.momentum for layer in layers]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    batches = examples = 0
    try:
        for inputs in dataloader:
            inputs = inputs.flatten(0, 1).to(device, non_blocking=True)
            assert torch.isfinite(model(inputs)).all(), 'Non-finite score during BN refresh'
            batches += 1
            examples += len(inputs)
            if batches == batch_limit:
                break
        assert all(int(layer.num_batches_tracked) == batches for layer in layers)
    finally:
        for layer, momentum in zip(layers, momenta, strict=True):
            layer.eval()
            layer.momentum = momentum
    return batches, examples
