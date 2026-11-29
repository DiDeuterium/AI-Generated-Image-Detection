"""NativeTextureBase architecture, adapted to direct RGB patches.

Copied from fqm/native_texture_base.py and lqy/{source_holdout,
canonical_augmentation,codec_scale}. The old two codec views are replaced by
identical raw RGB views: codec-change features are zero. No JPEG, resizing,
source metadata, or external weights enter this model.
"""
import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels, kernel, stride):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                                  padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels))

    def forward(self, inputs):
        return F.relu(inputs + self.conv(inputs))


class PixelTexture(nn.Module):
    def __init__(self, normalization='batch'):
        super().__init__()
        self.high_pass = nn.Parameter(torch.empty(9, 1, 5, 5))
        nn.init.normal_(self.high_pass, std=.10)
        layers = []
        previous = 24
        for channels in (24, 32, 48, 64):
            layers.extend((block(previous, channels, 3, 2), ResidualBlock(channels)))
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

    def embeddings(self, views):
        mapped = self.features(self.patch_features(views).contiguous(memory_format=torch.channels_last))
        coefficients = self.projection(mapped).float().flatten(2)
        centered = coefficients - coefficients.mean(dim=2, keepdim=True)
        scaled = centered * (centered.square().mean(dim=2, keepdim=True) + .01).rsqrt()
        covariance = (scaled @ scaled.transpose(1, 2)) / scaled.shape[2]
        flat = mapped.float().flatten(2)
        embeddings = torch.cat((flat.mean(dim=2), flat.std(dim=2, correction=0),
                                covariance[:, self.pairs[0], self.pairs[1]]), dim=1)
        return embeddings.reshape(len(views), views.shape[1], -1)

    def classify(self, patches):
        weights = self.attention(patches).float().softmax(dim=1)
        pooled = .5 * (patches.mean(dim=1) + (patches * weights).sum(dim=1))
        return self.classifier(pooled)

    def forward(self, views):
        return self.classify(self.embeddings(views))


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
