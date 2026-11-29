"""Auxiliary ranking on batches grouped by their train-time processing."""
import torch
from torch.nn import functional as F


def real_band_weights(margins, reference, quantiles, bandwidth):
    lo, hi = torch.quantile(reference, quantiles).unbind()
    real = margins.detach()
    distance = ((real - (lo + hi) * .5).abs() - (hi - lo) * .5).clamp_min(0)
    return (-distance / bandwidth).softmax(dim=0)


class ProcessingRanker:
    def __init__(self, spec, device, *, use_band):
        self.spec = spec
        self.use_band = use_band
        self.conditions = len(spec['branches'])
        self.quantiles = torch.as_tensor(spec['quantiles'], device=device)
        self.history = [torch.empty(0, device=device) for _ in range(self.conditions)]
        self.band_updates = 0

    def loss(self, logits, conditions, *, active):
        # Every row is an original real/fake training pair with shared processing.
        margins = (logits[:, 1] - logits[:, 0]).reshape(-1, 2)
        assert len(conditions) == len(margins)
        if not active and not self.use_band:
            return logits.new_zeros(())
        losses = []
        for index in range(self.conditions):
            real, fake = margins[conditions == index].unbind(dim=1)
            if len(real) == 0:
                continue
            reference = self.history[index]
            if self.use_band:
                self.history[index] = torch.cat((reference, real.detach()))[-self.spec['capacity']:].clone()
            if not active:
                continue
            pair_losses = F.softplus(real[:, None] - fake[None, :]).mean(dim=1)
            if self.use_band and len(reference) >= self.spec['min_history']:
                weights = real_band_weights(real, reference, self.quantiles, self.spec['bandwidth'])
                losses.append(weights @ pair_losses)
                self.band_updates += 1
            else:
                losses.append(pair_losses.mean())
        return torch.stack(losses).mean() if losses else logits.new_zeros(())
