"""EMA reweighting over existing training-processing branches, within each class."""
import torch
from torch.nn import functional as F


class HistoryRisk:
    def __init__(self, spec, device):
        self.spec = spec
        self.prior = torch.tensor(spec['prior'], dtype=torch.float32, device=device)
        self.ema = torch.zeros((2, len(self.prior)), device=device)

    def ratios(self, strength):
        weighted = (self.prior.log() + self.ema / self.spec['temperature']).softmax(dim=1)
        return (1 - strength) + strength * weighted / self.prior

    @torch.no_grad()
    def observe(self, losses, labels, branches):
        groups = labels * self.ema.shape[1] + branches
        members = F.one_hot(groups, num_classes=self.ema.numel()).to(dtype=losses.dtype)
        counts = members.sum(dim=0).reshape_as(self.ema)
        mean = (members.T @ losses).reshape_as(self.ema) / counts.clamp_min(1)
        updated = self.ema.lerp(mean, 1 - self.spec['ema_decay'])
        self.ema.copy_(torch.where(counts > 0, updated, self.ema))

    def loss(self, logits, labels, branches, strength):
        losses = F.cross_entropy(logits, labels, reduction='none')
        ratios = self.ratios(strength)[labels, branches]
        self.observe(losses.detach(), labels, branches)
        if strength == 0:
            return losses.mean()
        real = labels == 0
        fake = ~real
        real_weights = ratios * real
        fake_weights = ratios * fake
        return .5 * ((real_weights * losses).sum() / real_weights.sum()
                     + (fake_weights * losses).sum() / fake_weights.sum())
