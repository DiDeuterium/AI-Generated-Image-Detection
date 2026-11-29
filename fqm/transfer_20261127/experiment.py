"""Frozen, pixel-only, equal-budget augmentation experiment; no test-driven choices."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import PixelTexture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / 'dataset-new'
ARMS = ('control', 'history_mix')
PROFILES = ('native', 'jpeg_resize', 'resize_jpeg')
KERNELS = (Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_int(*parts):
    return int.from_bytes(sha256(':'.join(map(str, parts)).encode()).digest()[:8], 'little')


def jpeg(image, quality, subsampling):
    with io.BytesIO() as stream:
        image.save(stream, format='JPEG', quality=quality, subsampling=subsampling)
        stream.seek(0)
        with Image.open(stream) as opened:
            return opened.convert('RGB')


def parameters(seed, forced=None):
    rng = np.random.default_rng(seed)
    branch = forced or rng.choice(('light', 'jpeg_resize', 'resize_jpeg'), p=(.20, .50, .30))
    return {'branch': str(branch), 'side': int(round(512 * rng.uniform(.55, 1.25))),
            'kernel': int(rng.integers(3)), 'quality': int(rng.integers(65, 96)),
            'subsampling': int(rng.choice((0, 2)))}


def process(image, params):
    if params['branch'] == 'light':
        return image
    side = params['side']
    def resize(x):
        return x.resize((side, side), KERNELS[params['kernel']])
    def compress(x):
        return jpeg(x, params['quality'], params['subsampling'])
    if params['branch'] == 'jpeg_resize':
        return resize(compress(image))
    if params['branch'] == 'resize_jpeg':
        return compress(resize(image))
    raise ValueError(params)


def open_rgb(row):
    with Image.open(REPO / row['path']) as opened:
        if opened.size != (512, 512) or opened.mode != 'RGB' or opened.format != 'PNG':
            raise ValueError(f"Expected new 512 RGB PNG: {row['image_id']}")
        return opened.copy()


def patches(image, seed=None, count=4):
    array = np.asarray(image)
    height, width = array.shape[:2]
    if min(height, width) < 128:
        raise ValueError('Processing must preserve a native 128px patch')
    if seed is None:
        positions = [(round(y * (height - 128)), round(x * (width - 128)))
                     for y in (0., .5, 1.) for x in (0., .5, 1.)]
    else:
        rng = np.random.default_rng(seed)
        if rng.random() < .5:
            array = array[:, ::-1]
        if rng.random() < .5:
            array = array[::-1]
        positions = [(int(rng.integers(height - 127)), int(rng.integers(width - 127)))
                     for _ in range(count)]
    return np.stack([array[y:y+128, x:x+128].transpose(2, 0, 1) for y, x in positions]).copy()


def pixel_stats(image):
    gray = np.asarray(image, dtype=np.float32) @ np.array([.299, .587, .114], dtype=np.float32)
    dx = np.abs(np.diff(gray, axis=1))
    even, odd = float(dx[:, ::2].mean()), float(dx[:, 1::2].mean())
    borders = (np.arange(dx.shape[1]) + 1) % 8 == 0
    lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                 - gray[1:-1, :-2] - gray[1:-1, 2:]).mean() / 255
    return {'parity': max(even, odd) / (min(even, odd) + 1e-6),
            'block8': float(dx[:, borders].mean() / (dx[:, ~borders].mean() + 1e-6)),
            'laplacian': float(lap)}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    template = read_csv(DATA / 'sample_submission.csv')
    reference_path = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    reference = read_csv(reference_path)
    ids = [r['image_id'] for r in template]
    assert len(ids) == len(set(ids)) == 1000
    assert [r['image_id'] for r in reference] == ids
    assert len({r['image_id'] for r in reference}) == 1000
    assert set(r['label'] for r in reference) == {'0', '1'}
    mapping = read_csv(DATA / 'train_mapping.csv')
    for row in mapping:
        if row['image_id'] == 'train_7145.png':
            row.update(old_image_id='fake-1166.png', group='fake_native_256')
        if row['image_id'] == 'train_7208.png':
            row.update(old_image_id='fake-3438.png', group='fake_native_256')
    assert len({r['image_id'] for r in mapping}) == 8000
    assert len({r['old_image_id'] for r in mapping}) == 8000
    write_csv(output / 'train_mapping_corrected.csv', mapping)
    byid = {r['image_id']: r for r in mapping}
    audits = {r['image_id']: r for r in read_csv(REPO / 'fqm/runs/audit_new_20261125/images.csv')}
    original = read_csv(DATA / 'train_val.csv')
    assert len(original) == len({r['image_id'] for r in original}) == 8000
    assert Counter(r['split'] for r in original) == {'train': 6400, 'val': 1600}
    rows = []
    for row in original:
        assert row['label'] == byid[row['image_id']]['label']
        path = DATA / row['image_path']
        assert path.is_file(), path
        rows.append({'image_id': row['image_id'], 'label': int(row['label']),
                     'path': str(path.relative_to(REPO)), 'original_split': row['split'],
                     'role': 'train' if row['split'] == 'train' else '',
                     'source': byid[row['image_id']]['group'],
                     'laplacian': float(audits[row['image_id']]['laplacian']), 'sharp_reverse': 0})
    # Allocate exactly 400/200/200 per class, with source-stratified largest remainders.
    for label in (0, 1):
        val = [r for r in rows if r['original_split'] == 'val' and r['label'] == label]
        assert len(val) == 800
        buckets = defaultdict(list)
        for row in val:
            buckets[row['source']].append(row)
        remaining = {}
        for group, bucket in sorted(buckets.items()):
            bucket.sort(key=lambda r: seed_int('validation-v1', r['image_id']))
            remaining[group] = bucket
        for role, total in (('select', 400), ('calibrate', 200)):
            count = sum(map(len, remaining.values()))
            allocations = {g: len(b) * total // count for g, b in remaining.items()}
            extras = total - sum(allocations.values())
            order = sorted(remaining, key=lambda g: (-(len(remaining[g]) * total % count), g))
            for group in order[:extras]:
                allocations[group] += 1
            for group, bucket in remaining.items():
                n = allocations[group]
                for row in bucket[:n]:
                    row['role'] = role
                remaining[group] = bucket[n:]
        for bucket in remaining.values():
            for row in bucket:
                row['role'] = 'review'
    # Diagnostic only: predefine bottom-quartile real / top-quartile fake within each role.
    # This label-conditioned subset is a stress diagnostic, not an unbiased accuracy estimate.
    for role in ('select', 'calibrate', 'review'):
        for label in (0, 1):
            selected = sorted([r for r in rows if r['role'] == role and r['label'] == label],
                              key=lambda r: (r['laplacian'], r['image_id']), reverse=bool(label))
            for row in selected[:len(selected)//4]:
                row['sharp_reverse'] = 1
        medians = [np.median([r['laplacian'] for r in rows if r['role'] == role
                              and r['label'] == label and r['sharp_reverse']]) for label in (0, 1)]
        assert medians[0] < medians[1], medians
    write_csv(output / 'manifest.csv', rows)
    report = {'reference_check': {'n': 1000, 'id_order_unique_binary': True,
                                  'label_counts': dict(Counter(r['label'] for r in reference)),
                                  'reference_sha256': digest(reference_path),
                                  'template_sha256': digest(DATA / 'sample_submission.csv')},
              'roles': dict(Counter(r['role'] for r in rows)),
              'by_role_class_source': dict(Counter(f"{r['role']}/{r['label']}/{r['source']}" for r in rows)),
              'original_split_sha256': digest(DATA / 'train_val.csv'),
              'mapping_sha256': digest(output / 'train_mapping_corrected.csv'),
              'manifest_sha256': digest(output / 'manifest.csv'),
              'unseen_source_claim': False, 'test_used_for_augmentation_design': False}
    write_json(output / 'data_checks.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def manifest(protocol):
    rows = read_csv(protocol / 'manifest.csv')
    for row in rows:
        for field in ('label', 'sharp_reverse'):
            row[field] = int(row[field])
        row['laplacian'] = float(row['laplacian'])
    return rows


def preflight(protocol, pairs=256):
    rows = manifest(protocol)
    chosen = [sorted([r for r in rows if r['role'] == 'train' and r['label'] == label],
                     key=lambda r: seed_int('diagnostic-v1', r['image_id']))[:pairs] for label in (0, 1)]
    def render(job):
        index, label = job
        row = chosen[label][index]
        image = open_rgb(row)
        result = []
        for name in ('light', 'jpeg_resize', 'resize_jpeg', 'mixture'):
            stats = []
            for repeat in range(3):
                params = parameters(seed_int('diagnostic-params-v1', index, repeat),
                                    forced=None if name == 'mixture' else name)
                changed = process(image, params)
                stats.append(pixel_stats(changed))
            result.append({'image_id': row['image_id'], 'label': label, 'source': row['source'],
                           'processing': name, **{key: float(np.mean([s[key] for s in stats]))
                                                for key in stats[0]}})
        return result
    values = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(render, [(i, label) for i in range(pairs) for label in (0, 1)]):
            values.extend(result)
    write_csv(protocol / 'preflight_samples.csv', values)
    report = {}
    for name in ('light', 'jpeg_resize', 'resize_jpeg', 'mixture'):
        group = [r for r in values if r['processing'] == name]
        summary = {}
        labels = np.array([r['label'] for r in group])
        for key in ('parity', 'block8', 'laplacian'):
            scores = np.array([r[key] for r in group])
            medians = [float(np.median(scores[labels == label])) for label in (0, 1)]
            auc = float(roc_auc_score(labels, scores))
            summary[key] = {'real_median': medians[0], 'fake_median': medians[1],
                            'absolute_median_gap': abs(medians[1] - medians[0]),
                            'auroc': auc, 'direction_free_auroc': max(auc, 1-auc)}
        report[name] = summary
    baseline_gap = report['light']['parity']['absolute_median_gap']
    reduction = 1 - report['mixture']['parity']['absolute_median_gap'] / max(1e-8, baseline_gap)
    retention = min(report['mixture']['laplacian'][f'{label}_median'] /
                    report['light']['laplacian'][f'{label}_median'] for label in ('real', 'fake'))
    gate = {'parity_gap_reduction_fraction': reduction, 'min_sharpness_retained_fraction': retention,
            'both_orders_reduce_parity_gap': all(report[p]['parity']['absolute_median_gap'] < baseline_gap
                                                for p in ('jpeg_resize', 'resize_jpeg')),
            'criteria': 'mixture parity median-gap reduction >=30%; both orders improve; sharpness retention >=25%'}
    gate['passed'] = bool(reduction >= .30 and retention >= .25 and gate['both_orders_reduce_parity_gap'])
    report.update(gate=gate, diagnostic_pairs=pairs, repeats=3, data_scope='training_only')
    write_json(protocol / 'preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not gate['passed']:
        raise RuntimeError('Augmentation preflight failed; full training must not start')


def freeze(protocol):
    assert json.loads((protocol / 'preflight.json').read_text())['gate']['passed']
    config = {'seed': 42, 'epochs': 24, 'batch_images': 32, 'patches_per_image': 4,
              'patch_side': 128, 'updates_per_epoch': 200, 'lr': .001, 'min_lr': .00003,
              'weight_decay': .02, 'amp': False,
              'augmentation': {'mixture': {'light': .20, 'jpeg_resize': .50, 'resize_jpeg': .30},
                               'scale_uniform': [.55, 1.25], 'quality_uniform_integer': [65, 95],
                               'subsampling': [0, 2], 'kernels': ['bilinear', 'bicubic', 'lanczos'],
                               'parameters_exactly_paired_across_labels': True},
              'selection': 'maximize minimum AUROC over native, both order stresses, and native sharp-reversal subset; tie native AUROC, then earlier epoch',
              'stress_profiles': {'jpeg_resize': {'branch': 'jpeg_resize', 'side': 374, 'kernel': 1,
                                                  'quality': 81, 'subsampling': 2},
                                  'resize_jpeg': {'branch': 'resize_jpeg', 'side': 579, 'kernel': 0,
                                                  'quality': 89, 'subsampling': 0}},
              'calibration': 'native calibration only; maximize balanced accuracy; ties nearest 0.5 then larger threshold',
              'additional_operating_points': [0.8, 0.9],
              'inference': {'profile': 'native', 'patches': 'fixed 3x3 grid of 128px raw RGB patches',
                            'aggregation': 'NativeTextureBase mean/learned-attention feature pool',
                            'tta': False, 'ensemble': False},
              'data_sha256': digest(protocol / 'manifest.csv'),
              'preflight_sha256': digest(protocol / 'preflight.json'),
              'architecture_reference_sha256': {str(p.relative_to(REPO)): digest(p) for p in (REPO / 'fqm/native_texture_base.py', REPO / 'lqy/source_holdout.py', REPO / 'lqy/canonical_augmentation.py', REPO / 'lqy/codec_scale.py')},
              'code_sha256': {p.name: digest(p) for p in (HERE / 'experiment.py', HERE / 'model.py')}}
    write_json(protocol / 'protocol.json', config)
    print(json.dumps(config, indent=2), flush=True)


def load_protocol(protocol):
    config = json.loads((protocol / 'protocol.json').read_text())
    assert config['data_sha256'] == digest(protocol / 'manifest.csv')
    assert config['preflight_sha256'] == digest(protocol / 'preflight.json')
    for filename, fingerprint in config['code_sha256'].items():
        assert digest(HERE / filename) == fingerprint, f'Frozen code changed: {filename}'
    return config


class PairedTraining(Dataset):
    def __init__(self, rows, arm, epoch, config):
        self.groups = [[r for r in rows if r['role'] == 'train' and r['label'] == label] for label in (0, 1)]
        assert all(len(group) == 3200 for group in self.groups)
        rng = np.random.default_rng(seed_int('order-v1', config['seed'], epoch))
        self.orders = [rng.permutation(3200) for _ in (0, 1)]
        self.arm, self.epoch, self.config = arm, epoch, config

    def __len__(self):
        return 3200

    def __getitem__(self, index):
        seed = seed_int('train-processing-v1', self.config['seed'], self.epoch, index)
        params = parameters(seed)
        if self.arm == 'control':
            params['branch'] = 'light'
        # Exactly the same processing/crop draws for one real and one fake.
        rendered = []
        for label in (0, 1):
            row = self.groups[label][self.orders[label][index]]
            changed = process(open_rgb(row), params)
            rendered.append(patches(changed, seed=seed_int('crop-v1', self.epoch, index),
                                    count=self.config['patches_per_image']))
        return np.stack(rendered)


class Evaluation(Dataset):
    def __init__(self, rows, profile, config):
        self.rows, self.profile, self.config = rows, profile, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = open_rgb(self.rows[index])
        if self.profile != 'native':
            image = process(image, self.config['stress_profiles'][self.profile])
        return patches(image)


def loader(dataset, workers=6, batch=32):
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(42))


@torch.inference_mode()
def predict(model, rows, profile, config, device, workers=6):
    model.eval()
    scores = []
    for inputs in loader(Evaluation(rows, profile, config), workers=workers, batch=16):
        logits = model(inputs.to(device, non_blocking=True)).float()
        assert torch.isfinite(logits).all(), 'Non-finite inference'
        scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return np.asarray(scores)


def metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    predicted = scores >= threshold
    return {'n': len(labels), 'accuracy': float(accuracy_score(labels, predicted)),
            'real_recall': float(np.mean(~predicted[labels == 0])) if (labels == 0).any() else None,
            'fake_recall': float(np.mean(predicted[labels == 1])) if (labels == 1).any() else None,
            'auroc': float(roc_auc_score(labels, scores)) if len(set(labels.tolist())) == 2 else None,
            'threshold': float(threshold), 'predicted_fake': int(predicted.sum())}


def threshold_for_real(labels, scores, target):
    real = np.sort(np.asarray(scores)[np.asarray(labels) == 0])
    index = min(len(real) - 1, max(0, math.ceil(target * len(real)) - 1))
    return float(np.nextafter(real[index], np.inf))


def breakdown(rows, scores, threshold):
    labels = np.array([r['label'] for r in rows])
    result = {'all': metrics(labels, scores, threshold)}
    reverse = np.array([bool(r['sharp_reverse']) for r in rows])
    if reverse.any():
        result['sharp_reverse_diagnostic'] = metrics(labels[reverse], scores[reverse], threshold)
    result['by_source'] = {}
    for group in sorted({r['source'] for r in rows}):
        mask = np.array([r['source'] == group for r in rows])
        result['by_source'][group] = metrics(labels[mask], scores[mask], threshold)
    result['roc_operating_diagnostics'] = {}
    for target in (.8, .9):
        # Local ROC diagnostics, never reused as a calibrated deployment threshold.
        value = threshold_for_real(labels, scores, target)
        result['roc_operating_diagnostics'][str(target)] = metrics(labels, scores, value)
    return result


def select_checkpoint_metrics(rows, scores):
    labels = np.array([r['label'] for r in rows])
    reverse = np.array([bool(r['sharp_reverse']) for r in rows])
    aucs = {profile: float(roc_auc_score(labels, values)) for profile, values in scores.items()}
    aucs['sharp_reverse'] = float(roc_auc_score(labels[reverse], scores['native'][reverse]))
    return aucs, (min(aucs.values()), aucs['native'])


def train(protocol, arm, workers):
    config = load_protocol(protocol)
    run = protocol / arm
    run.mkdir(exist_ok=False)
    assert torch.cuda.is_available(), 'Training must use Slurm GPU'
    device = torch.device('cuda')
    torch.set_num_threads(4)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PixelTexture().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'],
                                                        eta_min=config['min_lr'])
    rows = manifest(protocol)
    selected = [r for r in rows if r['role'] == 'select']
    best, best_epoch, logs = (-1., -1.), None, []
    initial_hash = sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    print(json.dumps({'arm': arm, 'gpu': torch.cuda.get_device_name(), 'initial_weights_sha256': initial_hash,
                      'parameters': sum(p.numel() for p in model.parameters()), 'torch': torch.__version__,
                      'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'config': config}), flush=True)
    for epoch in range(1, config['epochs'] + 1):
        started = time.monotonic()
        model.train()
        total, count, correct, updates = 0., 0, 0, 0
        dataset = PairedTraining(rows, arm, epoch, config)
        for inputs in loader(dataset, workers=workers, batch=config['batch_images']//2):
            inputs = inputs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(inputs)//2)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(inputs)
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            count += len(inputs)
            updates += 1
        assert count == 6400 and updates == config['updates_per_epoch']
        lr = schedule.get_last_lr()[0]
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': schedule.state_dict(), 'epoch': epoch, 'arm': arm,
                    'initial_weights_sha256': initial_hash, 'protocol_sha256': digest(protocol / 'protocol.json'),
                    'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state()}, temp)
        temp.replace(checkpoint)
        scores = {profile: predict(model, selected, profile, config, device, workers) for profile in PROFILES}
        aucs, key = select_checkpoint_metrics(selected, scores)
        entry = {'epoch': epoch, 'train_loss': total/count, 'train_accuracy': correct/count,
                 'updates': updates, 'lr': lr, 'selection_aurocs': aucs, 'selection_min_auroc': key[0],
                 'seconds': time.monotonic() - started,
                 'native_diagnostics': breakdown(selected, scores['native'], .5),
                 'gradient_norm_last': float(norm)}
        logs.append(entry)
        if key > best:
            best, best_epoch = key, epoch
        entry['best_epoch_so_far'] = best_epoch
        write_json(run / 'epochs.json', logs)
        print(json.dumps(entry), flush=True)
    # The review split is not accessed for selecting weights or thresholds.
    chosen = run / f'epoch-{best_epoch:02d}.pt'
    state = torch.load(chosen, map_location=device, weights_only=True)
    model.load_state_dict(state['weights'])
    calibration = [r for r in rows if r['role'] == 'calibrate']
    labels = np.array([r['label'] for r in calibration])
    scores = predict(model, calibration, 'native', config, device, workers)
    candidates = np.r_[0., np.unique(scores), np.nextafter(scores.max(), np.inf), 1.]
    threshold = max(candidates, key=lambda t: (float(np.mean((scores >= t) == labels)), -abs(float(t)-.5), float(t)))
    thresholds = {'primary': float(threshold), **{f'real_{int(target*100)}': threshold_for_real(labels, scores, target)
                                                for target in config['additional_operating_points']}}
    lock = {'arm': arm, 'epoch': best_epoch, 'checkpoint': str(chosen.relative_to(protocol)),
            'checkpoint_sha256': digest(chosen), 'thresholds': thresholds,
            'inference': config['inference'], 'protocol_sha256': digest(protocol / 'protocol.json'),
            'initial_weights_sha256': initial_hash, 'selected_on': 'select_only',
            'calibrated_on': 'calibrate_only', 'test_accessed': False,
            'lock_created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    # Exclusive creation makes the deployment decision immutable within this run.
    with (run / 'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)
        stream.write('\n')
    calibration_report = {name: breakdown(calibration, scores, t) for name, t in thresholds.items()}
    write_json(run / 'calibration.json', calibration_report)
    review = [r for r in rows if r['role'] == 'review']
    review_report = {}
    for profile in PROFILES:
        scores = predict(model, review, profile, config, device, workers)
        review_report[profile] = {name: breakdown(review, scores, t) for name, t in thresholds.items()}
        write_csv(run / f'review_{profile}_scores.csv', [dict(image_id=r['image_id'], label=r['label'],
                                                           source=r['source'], score=float(s))
                                                       for r, s in zip(review, scores)])
    write_json(run / 'review.json', review_report)
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock,
                      'review_native': review_report['native']['primary']['all']}), flush=True)


def evaluate(protocol, workers):
    config = load_protocol(protocol)
    checks = json.loads((protocol / 'data_checks.json').read_text())['reference_check']
    # Validate BOTH deployment locks before reading any test pixels or reference labels.
    locks = {}
    for arm in ARMS:
        locks[arm] = json.loads((protocol / arm / 'lock.json').read_text())
        assert locks[arm]['protocol_sha256'] == digest(protocol / 'protocol.json')
        assert digest(protocol / locks[arm]['checkpoint']) == locks[arm]['checkpoint_sha256']
        assert locks[arm]['inference'] == config['inference']
    assert len({lock['initial_weights_sha256'] for lock in locks.values()}) == 1
    assert not (protocol / 'test_evaluation_started.json').exists(), 'Test evaluation already started'
    write_json(protocol / 'test_evaluation_started.json', {'locks': locks, 'selection_after_test_forbidden': True})
    reference_path = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    assert digest(reference_path) == checks['reference_sha256']
    assert digest(DATA / 'sample_submission.csv') == checks['template_sha256']
    template = read_csv(DATA / 'sample_submission.csv')
    reference = read_csv(reference_path)
    assert len(reference) == len({r['image_id'] for r in reference}) == 1000
    assert [r['image_id'] for r in template] == [r['image_id'] for r in reference]
    assert set(r['label'] for r in reference) == {'0', '1'}
    rows = [{'image_id': r['image_id'], 'path': str((DATA / 'dataset/test' / r['image_id']).relative_to(REPO)),
             'label': int(r['label'])} for r in reference]
    labels = np.array([r['label'] for r in rows])
    device = torch.device('cuda')
    torch.set_num_threads(4)
    report = {'reference_is_offline_not_official_ground_truth': True, 'target_accuracy': .8, 'arms': {}}
    all_scores = {}
    for arm in ARMS:
        model = PixelTexture().to(device)
        state = torch.load(protocol / locks[arm]['checkpoint'], map_location=device, weights_only=True)
        model.load_state_dict(state['weights'])
        scores = predict(model, rows, 'native', config, device, workers)
        all_scores[arm] = scores
        result = {name: metrics(labels, scores, threshold) for name, threshold in locks[arm]['thresholds'].items()}
        # Descriptive ROC metrics permit comparison at the same real recall.
        # No test-derived threshold is retained or applied to model predictions.
        fpr, tpr, _ = roc_curve(labels, scores)
        result['roc_fake_recall_at_real_recall'] = {
            str(target): float(np.interp(1-target, fpr, tpr)) for target in (.8, .9)}
        result['gap_to_target_percentage_points'] = (.8 - result['primary']['accuracy']) * 100
        result['lock_sha256'] = digest(protocol / arm / 'lock.json')
        report['arms'][arm] = result
        write_csv(protocol / arm / 'test_scores.csv', [dict(image_id=r['image_id'], label=r['label'], score=float(s),
                                                         prediction=int(s >= locks[arm]['thresholds']['primary']))
                                                     for r, s in zip(rows, scores)])
        print(json.dumps({'arm': arm, **result}), flush=True)
    # A paired uncertainty estimate reports experimental evidence without changing either model.
    correct = {a: (all_scores[a] >= locks[a]['thresholds']['primary']) == labels for a in ARMS}
    delta = correct['history_mix'].astype(float) - correct['control'].astype(float)
    rng = np.random.default_rng(20261127)
    boot = np.mean(delta[rng.integers(0, len(delta), size=(4000, len(delta)))], axis=1)
    report['paired_accuracy_gain'] = {'estimate': float(delta.mean()), 'bootstrap_95_interval': np.quantile(boot, [.025, .975]).tolist()}
    write_json(protocol / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def smoke(protocol):
    config = load_protocol(protocol)
    torch.set_num_threads(4)
    rows = manifest(protocol)
    first = PairedTraining(rows, 'control', 1, config)[0]
    second = PairedTraining(rows, 'history_mix', 1, config)[0]
    assert first.shape == second.shape == (2, 4, 3, 128, 128)
    assert first.dtype == second.dtype == np.uint8
    assert all(r['role'] == 'train' for group in PairedTraining(rows, 'history_mix', 1, config).groups for r in group)
    torch.manual_seed(42)
    model = PixelTexture()
    inputs = torch.from_numpy(second)
    logits = model(inputs)
    loss = F.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.inference_mode():
        a, b = model(inputs), model(inputs[:, [3, 1, 0, 2]])
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    for role in ('select', 'calibrate', 'review'):
        subset = [r for r in rows if r['role'] == role]
        assert Counter(r['label'] for r in subset) == {0: len(subset)//2, 1: len(subset)//2}
    toy_labels, toy_scores = np.array([0, 0, 0, 0, 1, 1]), np.array([.1, .1, .3, .8, .2, .9])
    threshold = threshold_for_real(toy_labels, toy_scores, .75)
    assert metrics(toy_labels, toy_scores, threshold)['real_recall'] == .75
    print(json.dumps({'stage': 'CPU smoke PASS', 'shape': list(first.shape), 'loss': float(loss.detach()),
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'checks': ['split isolation', 'balanced roles', 'forward/backward finite',
                                 'patch permutation invariance', 'calibration ties']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'preflight', 'freeze', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--protocol', type=Path, default=HERE / 'protocol')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pairs', type=int, default=256)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.protocol)
    elif args.command == 'preflight':
        preflight(args.protocol, args.pairs)
    elif args.command == 'freeze':
        freeze(args.protocol)
    elif args.command == 'smoke':
        smoke(args.protocol)
    elif args.command == 'train':
        assert args.arm is not None
        train(args.protocol, args.arm, args.workers)
    else:
        evaluate(args.protocol, args.workers)


if __name__ == '__main__':
    main()
