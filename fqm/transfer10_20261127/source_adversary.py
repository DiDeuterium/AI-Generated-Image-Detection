"""Train-only adversarial supervision on within-class source proxies."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


def fit_source_groups(rows):
    counts = [Counter(r['source'] for r in rows if r['role'] == 'train' and r['label'] == label)
              for label in (0, 1)]
    groups = [sorted(by_source) for by_source in counts]
    assert [len(items) for items in groups] == [4, 4]
    return {'groups': groups, 'counts': [[class_counts[g] for g in order]
                                       for class_counts, order in zip(counts, groups, strict=True)]}


def source_weights(spec, device):
    count = torch.tensor(spec['counts'], dtype=torch.float32, device=device)
    return (count.sum(dim=1, keepdim=True) / count).sqrt()


def source_head(model, spec, seed, device):
    width = model.attention.in_features
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 2)
        head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, sum(map(len, spec['groups']))))
    return head.to(device)


def reverse_gradient(features, strength):
    fixed = features.detach()
    return fixed + strength * (fixed - features)


def adversary_loss(head, features, labels, sources, weights, strength):
    outputs = head(reverse_gradient(features, strength))
    rows = torch.arange(len(labels), device=labels.device)
    logits = outputs.reshape(len(labels), 2, -1)[rows, labels]
    sample_weights = weights[labels, sources]
    losses = F.cross_entropy(logits, sources, reduction='none')
    loss = (losses * sample_weights).sum() / sample_weights.sum()
    return loss, logits.detach().argmax(dim=1)
