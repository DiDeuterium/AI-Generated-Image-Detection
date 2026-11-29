"""Use the existing forensic readout on different native patch sizes."""
import numpy as np
import torch


def larger_patches(image, seed=None, count=4, grid=4):
    side = 192
    array = np.asarray(image)
    height, width = array.shape[:2]
    assert min(height, width) >= side
    if seed is None:
        axes = np.linspace(0., 1., grid)
        positions = [(round(y * (height - side)), round(x * (width - side))) for y in axes for x in axes]
    else:
        rng = np.random.default_rng(seed)
        if rng.random() < .5:
            array = array[:, ::-1]
        if rng.random() < .5:
            array = array[::-1]
        positions = [(int(rng.integers(height - side + 1)), int(rng.integers(width - side + 1)))
                     for _ in range(count)]
    return np.stack([array[y:y+side, x:x+side].transpose(2, 0, 1) for y, x in positions])


def axis_statistics(profile):
    # Analogue of the 120 positions kept at side 128. Leave a multiple of
    # eight positions so phase counts are balanced.
    profile = profile[..., 3:187]
    scale = profile.mean(dim=-1, keepdim=True).clamp_min(1 / 255)
    by_eight = profile.unflatten(-1, (-1, 8)).mean(dim=-2) / scale
    by_two = by_eight.unflatten(-1, (-1, 2)).mean(dim=-2)
    return torch.stack((by_two.amax(dim=-1) - by_two.amin(dim=-1),
                        by_eight.amax(dim=-1) - by_eight.mean(dim=-1),
                        by_eight.std(dim=-1, correction=0)), dim=-1)


def grid_statistics(views, helpers):
    if views.shape[-1] == 128:
        return helpers.patch_grid_statistics(views)
    assert views.shape[-2:] == (192, 192)
    red, green, blue = (views.float() / 255).unbind(dim=-3)
    gray = .299 * red + .587 * green + .114 * blue
    hor = axis_statistics(gray.diff(dim=-1).abs().mean(dim=-2))
    ver = axis_statistics(gray.diff(dim=-2).abs().mean(dim=-1))
    return torch.log1p(16 * torch.cat(((hor + ver) * .5, (hor - ver).abs()), dim=-1))


def flexible_detector(base, helpers):
    class Detector(base):
        def forward(self, views):
            mapped = self.features(self.patch_features(views).contiguous(memory_format=torch.channels_last))
            coefficients = self.projection(mapped).float().flatten(2)
            centered = coefficients - coefficients.mean(dim=2, keepdim=True)
            scaled = centered * (centered.square().mean(dim=2, keepdim=True) + .01).rsqrt()
            covariance = (scaled @ scaled.transpose(1, 2)) / scaled.shape[2]
            flat = mapped.float().flatten(2)
            embeddings = torch.cat((flat.mean(dim=2), flat.std(dim=2, correction=0),
                                    covariance[:, self.pairs[0], self.pairs[1]]), dim=1)
            patches = embeddings.reshape(len(views), views.shape[1], -1)
            attention = self.attention(patches).float().softmax(dim=1)
            pooled = .5 * (patches.mean(dim=1) + (patches * attention).sum(dim=1))
            local_grid = grid_statistics(views, helpers)
            pooled = pooled + self.grid_projection(helpers.pool_grid_statistics(local_grid))
            pooled = pooled + self.detail_projection(helpers.pool_features(helpers.chroma_detail(views)))
            logits = self.classifier(pooled)
            local = self.evidence_head(torch.cat((patches, local_grid), dim=-1)).squeeze(-1)
            correction = self.evidence_gain.tanh() * helpers.localized_evidence(local).tanh()
            return logits + .5 * torch.stack((-correction, correction), dim=-1)

    return Detector
