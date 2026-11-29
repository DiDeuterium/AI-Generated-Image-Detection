"""Measure frozen grid16 sensitivity to pixel replay on development splits."""
import argparse
from collections import Counter
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
ROUND22 = HERE.parent / 'transfer22_20261128'
spec = importlib.util.spec_from_file_location('round22', ROUND22 / 'experiment.py')
round22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(round22)
from experiment import loader, open_rgb, patches, threshold_for_real

ROLES = {'select': 800, 'review': 400}
# Fixed factors relative to the canonical 512 canvas, independent of test dimensions.
VIEWS = {
    'native': ('identity', 512),
    'crop_mild': ('crop_resize', round(512 / 1.125)),
    'crop_strong': ('crop_resize', round(512 / 1.5)),
    'down_up': ('down_up', round(512 * .75)),
}
KERNEL = Image.Resampling.LANCZOS


class Replay(Dataset):
    def __init__(self, rows, method, side):
        self.rows, self.method, self.side = rows, method, side

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = open_rgb(self.rows[index])
        if self.method == 'crop_resize':
            left = (512 - self.side) // 2
            image = image.crop((left, left, left + self.side, left + self.side))
        elif self.method == 'down_up':
            image = image.resize((self.side, self.side), KERNEL)
        if self.method != 'identity':
            image = image.resize((512, 512), KERNEL)
        return patches(image, grid_points=4)


@torch.inference_mode()
def infer(model, device, dataset, workers):
    model.eval()
    batches = {'score': [], 'embedding': [], 'local_margin': []}

    def embedding(module, inputs):
        batches['embedding'].append(inputs[0].float().cpu().numpy())

    def local_margin(module, inputs, output):
        batches['local_margin'].append(output.squeeze(-1).float().cpu().numpy())

    handles = (model.classifier.register_forward_pre_hook(embedding),
               model.evidence_head.register_forward_hook(local_margin))
    try:
        for batch in loader(dataset, workers=workers, batch=16):
            logits = model(batch.to(device, non_blocking=True)).float()
            batches['score'].append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    outputs = {name: np.concatenate(values) for name, values in batches.items()}
    assert all(len(value) == len(dataset) and np.isfinite(value).all() for value in outputs.values())
    assert outputs['local_margin'].shape == (len(dataset), 16)
    return outputs


def summarize(labels, sources, score, threshold):
    result = round22.metrics(labels, score, threshold)
    operating = threshold_for_real(labels, score, .8)
    result['working_point'] = round22.metrics(labels, score, operating)
    result['operating_band_fake_recall'] = round22.roc_operating_band(labels, score)
    result['by_source'] = {
        source: {
            'locked': round22.metrics(labels[mask], score[mask], threshold),
            'working_point': round22.metrics(labels[mask], score[mask], operating),
        }
        for source in sorted(set(sources))
        for mask in [sources == source]
    }
    return result


def paired_difference(labels, baseline, changed, threshold, draws=3000):
    rng = np.random.default_rng(20261128)
    real = np.flatnonzero(labels == 0)
    fake = np.flatnonzero(labels == 1)
    real_draw = rng.choice(real, (draws, len(real)))
    fake_draw = rng.choice(fake, (draws, len(fake)))

    def values(scores, real_indices, fake_indices):
        r, f = scores[real_indices], scores[fake_indices]
        # A fake score must be strictly above the kth real score, consistent
        # with threshold_for_real and with preserving real recall under ties.
        k = int(np.ceil(.8 * len(real))) - 1
        cutoff = np.partition(r, k, axis=-1)[..., k]
        return {
            'operating_fake_recall': (f > np.expand_dims(cutoff, -1)).mean(axis=-1),
            'locked_real_recall': (r < threshold).mean(axis=-1),
            'locked_fake_recall': (f >= threshold).mean(axis=-1),
        }

    base = values(baseline, real, fake)
    other = values(changed, real, fake)
    base_boot = values(baseline, real_draw, fake_draw)
    other_boot = values(changed, real_draw, fake_draw)
    return {
        key: {'delta': float(other[key] - base[key]),
              'bootstrap_95_interval': np.quantile(other_boot[key] - base_boot[key], [.025, .975]).tolist()}
        for key in base
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    protocol = ROUND22 / 'protocol'
    _, _, checkpoint = round22.load_config(protocol)
    lock = round22.read_json(protocol / 'lock.json')
    assert lock['test_accessed'] is False
    assert lock['protocol_sha256'] == round22.digest(protocol / 'protocol.json')
    assert lock['checkpoint_sha256'] == checkpoint['checkpoint_sha256']
    arm = lock['locked_areas']['grid16']
    assert arm['grid_points'] == 4
    threshold = arm['thresholds']['primary']
    rows = round22.manifest(round22.SOURCE)
    model, device = round22.load_model(checkpoint)
    report = {
        'test_accessed': False, 'checkpoint_sha256': checkpoint['checkpoint_sha256'],
        'development_manifest_sha256': round22.digest(round22.SOURCE / 'manifest.csv'),
        'source_lock_sha256': round22.digest(protocol / 'lock.json'),
        'code_sha256': round22.digest(Path(__file__)), 'gpu': torch.cuda.get_device_name(),
        'locked_threshold': threshold, 'views': VIEWS, 'kernel': 'LANCZOS',
        'paired_bootstrap_draws': 3000, 'roles': {},
    }
    arrays = {}
    for role, count in ROLES.items():
        subset = [row for row in rows if row['role'] == role]
        assert len({row['image_id'] for row in subset}) == count
        for row in subset:
            class_dir = '0_real' if row['label'] == 0 else '1_fake'
            assert row['path'] == f"dataset-new/dataset/train/{class_dir}/{row['image_id']}"
            assert '/' not in row['image_id']
        assert Counter(row['label'] for row in subset) == {0: count // 2, 1: count // 2}
        if args.smoke:
            subset = [row for row in subset if row['label'] == 0][:8] + [
                row for row in subset if row['label'] == 1][:8]
        labels = np.array([row['label'] for row in subset])
        sources = np.array([row['source'] for row in subset])
        arrays[role + '__image_id'] = np.array([row['image_id'] for row in subset])
        arrays[role + '__label'] = labels
        arrays[role + '__source'] = sources
        role_report = report['roles'][role] = {'conditions': {}, 'paired': {}}
        scores = {}
        for name, (method, side) in VIEWS.items():
            out = infer(model, device, Replay(subset, method, side), args.workers)
            for feature, value in out.items():
                arrays[f'{role}__{name}__{feature}'] = value
            scores[name] = out['score'].astype(np.float64)
            values = summarize(labels, sources, scores[name], threshold)
            role_report['conditions'][name] = values
            print(role, name, values['working_point']['fake_recall'], flush=True)
        # Compare the custom replay path with the unchanged inference implementation.
        original = round22.predict(model, subset, 'native', {}, device, args.workers, grid_points=4)
        assert np.array_equal(original, scores['native']), 'Native grid16 parity failure'
        for name in ('crop_mild', 'crop_strong', 'down_up'):
            role_report['paired'][name + '_minus_native'] = paired_difference(
                labels, scores['native'], scores[name], threshold)
        role_report['paired']['crop_strong_minus_crop_mild'] = paired_difference(
            labels, scores['crop_mild'], scores['crop_strong'], threshold)
    if not args.smoke:
        np.savez_compressed(HERE / 'features.npz', **arrays)
        round22.write_json(HERE / 'diagnosis.json', report)
    print('GPU replay smoke passed' if args.smoke else 'GPU replay complete', flush=True)


if __name__ == '__main__':
    main()
