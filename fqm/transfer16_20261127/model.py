"""NativeTextureBase architecture, adapted to direct RGB patches.

Copied from fqm/native_texture_base.py and lqy/{source_holdout,
canonical_augmentation,codec_scale}. The old two codec views are replaced by
identical raw RGB views: codec-change features are zero. No JPEG, resizing,
source metadata, or external weights enter this model.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from grid_statistics import patch_grid_statistics, pool_grid_statistics
from texture_statistics import chroma_detail, pool_features, residual_shape


def block(in_channels, out_channels, kernel, stride):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                                  padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class ResidualBlock(nn.Module):
    def __init__(self, channels, *, downsample_after=False):
        super().__init__()
        self.downsample_after = downsample_after
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels))

    def forward(self, inputs):
        output = F.relu(inputs + self.conv(inputs))
        if self.downsample_after:
            return output[:, :, ::2, ::2].contiguous(memory_format=torch.channels_last)
        return output


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = 8 * channels
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, hidden, bias=False)
        self.project = nn.Linear(hidden, channels, bias=False)
        self.scale = nn.Parameter(torch.full((channels,), .1))

    def forward(self, inputs):
        mapped = self.spatial(inputs).permute(0, 2, 3, 1)
        mapped = self.project(F.gelu(self.expand(self.norm(mapped)))) * self.scale
        return inputs + mapped.permute(0, 3, 1, 2)


class PixelTexture(nn.Module):
    def __init__(self, normalization='batch', objective='cross_entropy', detail_family=None, backbone='baseline'):
        super().__init__()
        self.high_pass = nn.Parameter(torch.empty(9, 1, 5, 5))
        nn.init.normal_(self.high_pass, std=.10)
        assert backbone in ('baseline', 'delayed_stride', 'convnext_blocks', 'mid_readout')
        self.backbone = backbone
        layers = []
        widths = (24, 32, 48, 64)
        previous = 24
        for index, channels in enumerate(widths):
            delay = backbone == 'delayed_stride' and index == 0
            layers.extend((block(previous, channels, 3, 1 if delay else 2),
                           ResidualBlock(channels, downsample_after=delay)))
            previous = channels
        self.features = nn.Sequential(*layers)
        self.projection = nn.Conv2d(64, 16, 1, bias=False)
        self.register_buffer('pairs', torch.triu_indices(16, 16, offset=1))
        width = 128 + self.pairs.shape[1]
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(),
                                        nn.Dropout(.15), nn.Linear(64, 2))
        self.attention = nn.Linear(width, 1)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        if normalization not in ('batch','group1','group8'):
            raise ValueError(normalization)
        if normalization != 'batch':
            replace_batch_norm(self.features, 1 if normalization == 'group1' else 8)
        self.normalization = normalization
        self.objective = objective
        if objective in ('phase_grid', 'patch_evidence'):
            # The projection starts at zero so base logits and RNG match the control.
            with torch.random.fork_rng(devices=[]):
                self.grid_projection = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, width, bias=False))
            nn.init.zeros_(self.grid_projection[-1].weight)
        else:
            assert objective == 'cross_entropy'
            self.grid_projection = None
        if objective == 'patch_evidence':
            # Seed the extra head separately and keep the shared model RNG unchanged.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 1)
                self.evidence_head = nn.Sequential(nn.LayerNorm(width + 6), nn.Linear(width + 6, 1))
            self.evidence_gain = nn.Parameter(torch.zeros(()))
        self.detail_family = detail_family
        self.detail_projection = None
        if detail_family is not None:
            assert objective == 'patch_evidence'
            in_width = {'chroma': 16, 'shape': 20, 'chroma_shape': 36}[detail_family]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 3)
                self.detail_projection = nn.Sequential(
                    nn.Linear(in_width, 16), nn.GELU(), nn.Linear(16, width, bias=False)
                )
            nn.init.zeros_(self.detail_projection[-1].weight)

        # Initialize shared modules first and leave their RNG stream untouched.
        self.mid_projection = None
        if backbone == 'convnext_blocks':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 4)
                for index, channels in enumerate(widths):
                    self.features[2 * index + 1] = ConvNeXtBlock(channels)
        if backbone == 'mid_readout':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 5)
                self.mid_projection = nn.Sequential(
                    nn.Linear(2 * widths[2], 16), nn.GELU(), nn.Linear(16, width, bias=False)
                )
            nn.init.zeros_(self.mid_projection[-1].weight)

    def patch_features(self, views):
        pixels = views.flatten(0, 1).float() / 255
        rgb = pixels - .5
        residual = pixels - F.avg_pool2d(pixels, 3, stride=1, padding=1, count_include_pad=False)
        energy = F.avg_pool2d(residual.square(), 9, stride=1, padding=4, count_include_pad=False)
        scale = (energy + (4 / 255) ** 2).sqrt()
        kernels = self.high_pass - self.high_pass.mean(dim=(2, 3), keepdim=True)
        learned = F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode='reflect'), kernels, groups=3)
        zeros = torch.zeros_like(residual)
        return torch.cat((rgb, 6 * residual, zeros, (residual / scale).tanh(), zeros, 6 * learned), dim=1)

    def forward(self, views):
        mapped = self.patch_features(views).contiguous(memory_format=torch.channels_last)
        mid_stats = None
        for index, layer in enumerate(self.features):
            mapped = layer(mapped)
            if self.mid_projection is not None and index == 5:
                mid = mapped.float().flatten(2)
                mid_stats = torch.cat((mid.mean(dim=2), mid.std(dim=2, correction=0)), dim=1)
        coefficients = self.projection(mapped).float().flatten(2)
        centered = coefficients - coefficients.mean(dim=2, keepdim=True)
        scaled = centered * (centered.square().mean(dim=2, keepdim=True) + .01).rsqrt()
        covariance = (scaled @ scaled.transpose(1, 2)) / scaled.shape[2]
        flat = mapped.float().flatten(2)
        embeddings = torch.cat((flat.mean(dim=2), flat.std(dim=2, correction=0),
                                covariance[:, self.pairs[0], self.pairs[1]]), dim=1)
        patches = embeddings.reshape(len(views), views.shape[1], -1)
        weights = self.attention(patches).float().softmax(dim=1)
        pooled = .5 * (patches.mean(dim=1) + (patches * weights).sum(dim=1))
        if self.mid_projection is not None:
            mid_by_image = mid_stats.reshape(len(views), views.shape[1], -1).mean(dim=1)
            pooled = pooled + self.mid_projection(mid_by_image)
        if self.grid_projection is None:
            return self.classifier(pooled)
        local_grid = patch_grid_statistics(views)
        pooled = pooled + self.grid_projection(pool_grid_statistics(local_grid))
        if self.detail_projection is not None:
            features = []
            if self.detail_family in ('chroma', 'chroma_shape'):
                features.append(pool_features(chroma_detail(views)))
            if self.detail_family in ('shape', 'chroma_shape'):
                features.append(pool_features(residual_shape(views)))
            pooled = pooled + self.detail_projection(torch.cat(features, dim=-1))
        logits = self.classifier(pooled)
        if self.objective == 'patch_evidence':
            local = self.evidence_head(torch.cat((patches, local_grid), dim=-1)).squeeze(-1)
            correction = self.evidence_gain.tanh() * localized_evidence(local).tanh()
            logits = logits + .5 * torch.stack((-correction, correction), dim=-1)
        return logits


def localized_evidence(local_margins):
    """Measure excess local evidence over the image's uniform patch mean."""
    temperature = .5
    centered = local_margins - local_margins.mean(dim=-1, keepdim=True)
    return temperature * (
        torch.logsumexp(centered / temperature, dim=-1) - math.log(centered.shape[-1])
    )


def replace_batch_norm(module, groups):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            replacement = nn.GroupNorm(groups, child.num_features, eps=child.eps, affine=True)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
        else:
            replace_batch_norm(child, groups)
