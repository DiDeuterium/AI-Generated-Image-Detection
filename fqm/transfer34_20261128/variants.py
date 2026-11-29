"""Within-label source evidence and same-class patch exchange."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def hierarchical_detector(base, helpers):
    class SourceDetector(base):
        def __init__(self):
            super().__init__()
            self.source_head = nn.Linear(248, 8)
            nn.init.zeros_(self.source_head.weight)
            nn.init.zeros_(self.source_head.bias)

        def forward(self, views, return_sources=False):
            mapped = self.features(self.patch_features(views).contiguous(memory_format=torch.channels_last))
            coeff = self.projection(mapped).float().flatten(2)
            centered = coeff - coeff.mean(dim=2, keepdim=True)
            scaled = centered * (centered.square().mean(dim=2, keepdim=True) + .01).rsqrt()
            covariance = (scaled @ scaled.transpose(1, 2)) / scaled.shape[2]
            flat = mapped.float().flatten(2)
            embeddings = torch.cat((flat.mean(dim=2), flat.std(dim=2, correction=0),
                                    covariance[:, self.pairs[0], self.pairs[1]]), dim=1)
            patches = embeddings.reshape(len(views), views.shape[1], -1)
            attention = self.attention(patches).float().softmax(dim=1)
            pooled = .5 * (patches.mean(dim=1) + (patches * attention).sum(dim=1))
            grid = helpers.patch_grid_statistics(views)
            pooled = pooled + self.grid_projection(helpers.pool_grid_statistics(grid))
            pooled = pooled + self.detail_projection(helpers.pool_features(helpers.chroma_detail(views)))
            logits = self.classifier(pooled)
            local = self.evidence_head(torch.cat((patches, grid), dim=-1)).squeeze(-1)
            correction = self.evidence_gain.tanh() * helpers.localized_evidence(local).tanh()
            logits = logits + .5 * torch.stack((-correction, correction), dim=-1)
            group_scores = self.source_head(pooled).unflatten(-1, (2, 4))
            logits = logits + .5 * (group_scores.logsumexp(dim=-1) - math.log(4.))
            if return_sources:
                return logits, group_scores
            return logits

    return SourceDetector


def exchange_same_class(pairs):
    # Roll only the pair dimension. Every donor retains the recipient's class,
    # and each original patch still appears once in the resulting batch.
    out = pairs.clone()
    out[:, :, 2:] = pairs[:, :, 2:].roll(shifts=1, dims=0)
    return out


def within_class_source_loss(scores, labels, sources):
    return F.cross_entropy(scores[torch.arange(len(labels), device=labels.device), labels], sources)
