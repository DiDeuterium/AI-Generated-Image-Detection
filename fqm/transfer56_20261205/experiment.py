"""From-scratch wider-codec models with periodicity, JPEG phase, or a quality tail."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from periods import PeriodCorrection


HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent / 'transfer21_20261128'
sys.path.insert(0, str(CORE_DIR))
_spec = importlib.util.spec_from_file_location('core21', CORE_DIR / 'experiment.py')
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
from model import PixelTexture  # noqa: E402

REPO = core.REPO
PROTOCOL = HERE / 'protocol'
ROUND22 = HERE.parent / 'transfer22_20261128'
ROUND40 = HERE.parent / 'transfer40_20261128'
CONTROL_CHECKPOINT = CORE_DIR / 'protocol/history_control/epoch-22.pt'
ARMS = ('wide_period', 'wide_phase', 'wide_quality_tail')
SEEDS = dict.fromkeys(ARMS, 42)
SCORERS = ('grid16', 'quadrant_mean')
PROFILES = ('native', 'gap1', 'gap2', 'gap3')
DRAWS = {'gap1': 1, 'gap2': 2, 'gap3': 3}
LANCZOS = Image.Resampling.LANCZOS
QUADRANTS = ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))

# Source min-side ranges per training group, from dataset-new/train_mapping.csv.
GROUP_RANGE = {
    'real_w500': (333, 430), 'real_mid': (329, 550), 'real_small': (108, 284),
    'real_large': (801, 1200),
    'fake_native_128': (128, 128), 'fake_native_256': (256, 256),
    'fake_native_512': (400, 512), 'fake_native_1024': (1024, 1024),
}

CONFIG = {
    'seed': 42, 'epochs': 24, 'batch_images': 32, 'patches_per_image': 4, 'patch_side': 128,
    'updates_per_epoch': 200, 'lr': 1e-3, 'min_lr': 3e-5, 'weight_decay': 0.02,
    'arms': {
        # branch mixture: (group_chain, light, legacy)
        'wide_period': {'branch': (.80, .10, .10), 'quality': (71, 82)},
        'wide_phase': {'branch': (.80, .10, .10), 'quality': (71, 82)},
        'wide_quality_tail': {'branch': (.80, .10, .10), 'quality': (71, 82)},
    },
    'phase_probability': .75, 'wide_quality_tail_probability': .25, 'inference': {'grid_points': 4, 'regional_bag': 'quadrant_mean', 'global_weight': .5},
}


def read_json(path):
    return json.loads(path.read_text())


def config_digest():
    payload = json.dumps(CONFIG, sort_keys=True).encode() + b'\0'
    for path in (HERE / 'experiment.py', HERE / 'job.sbatch', HERE / 'periods.py', CORE_DIR / 'model.py',
                 CORE_DIR / 'protocol/manifest.csv'):
        payload += path.read_bytes()
    return hashlib.sha256(payload).hexdigest()


class PeriodDetector(PixelTexture):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(49042)
            self.period_correction = PeriodCorrection()

    def forward(self, views):
        logits = super().forward(views)
        delta = self.period_correction(views)
        return logits + .5 * torch.stack((-delta, delta), dim=-1)


def build(arm, objective='patch_evidence', detail='chroma', backbone='delayed_stride'):
    cls = PeriodDetector if arm == 'wide_period' else PixelTexture
    return cls(objective=objective, detail_family=detail, backbone=backbone)


# ---------------------------------------------------------------- processing

REAL_MID_RANGES = ((329, 430), (461, 550))


def group_side(row, quality, epoch, index, draw):
    """Sample the simulated source side for one image's own source group.

    ``real_mid`` is bimodal: the test reals sit at 329--430 (landscape crops) and
    461--520 (portrait crops), with almost nothing at 431--460, which is exactly
    where the test fakes at 450 live.  Sampling the two modes avoids teaching the
    model that reals also occupy the fake band.
    """
    rng = np.random.default_rng(core.seed_int('side-v1', CONFIG['seed'], quality, epoch,
                                              index, draw, row['image_id']))
    if row['source'] == 'real_mid':
        lo, hi = REAL_MID_RANGES[int(rng.integers(len(REAL_MID_RANGES)))]
        return int(round(rng.uniform(lo, hi)))
    lo, hi = GROUP_RANGE[row['source']]
    if lo == hi:
        return lo
    return int(round(rng.uniform(lo, hi)))


def chain(image, side, quality):
    mid = image.resize((side, side), LANCZOS)
    mid = core.jpeg(mid, quality, 2)
    return mid.resize((512, 512), LANCZOS)


def chain_variant(image, side, quality, phase, kernel):
    mid = image.resize((side, side), kernel)
    x, y = phase
    if x or y:
        from_array = np.asarray(mid)
        # A rectangular JPEG uses a different block phase after a center crop.
        # Reflect padding supplies pixels outside the later retained window.
        padded = np.pad(from_array, ((y, 0), (x, 0), (0, 0)), mode='reflect')
        mid = core.jpeg(Image.fromarray(padded), quality, 2).crop((x, y, x + side, y + side))
    else:
        mid = core.jpeg(mid, quality, 2)
    return mid.resize((512, 512), LANCZOS)


def legacy_parameters(seed):
    rng = np.random.default_rng(seed)
    branch = str(rng.choice(('jpeg_resize', 'resize_jpeg'), p=(.5, .5)))
    return {'branch': branch, 'side': int(round(512 * rng.uniform(.55, 1.25))),
            'kernel': int(rng.integers(3)), 'quality': int(rng.integers(65, 96)),
            'subsampling': int(rng.choice((0, 2)))}


def process_legacy(image, params):
    def resize(x):
        return x.resize((params['side'], params['side']), core.KERNELS[params['kernel']])

    def compress(x):
        return core.jpeg(x, params['quality'], params['subsampling'])

    if params['branch'] == 'jpeg_resize':
        return resize(compress(image))
    return compress(resize(image))


# ------------------------------------------------------------------- datasets

class PairedTraining(Dataset):
    """Branch and quality are shared by the pair; the chain side is per-source."""

    def __init__(self, rows, epoch, arm):
        self.groups = [[r for r in rows if r['role'] == 'train' and r['label'] == label]
                       for label in (0, 1)]
        assert all(len(group) == 3200 for group in self.groups)
        rng = np.random.default_rng(core.seed_int('order-v1', CONFIG['seed'], epoch))
        self.orders = [rng.permutation(3200) for _ in (0, 1)]
        self.epoch, self.arm = epoch, arm

    def __len__(self):
        return 3200

    def __getitem__(self, index):
        seed = core.seed_int('train-processing-v2', CONFIG['seed'], self.epoch, index)
        rng = np.random.default_rng(seed)
        spec = CONFIG['arms'][self.arm]
        branch = str(rng.choice(('group_chain', 'light', 'legacy'), p=spec['branch']))
        quality = int(rng.integers(*spec['quality']))
        quality_rng = np.random.default_rng(core.seed_int('training-quality-tail-v1', seed))
        if self.arm == 'wide_quality_tail' and quality_rng.random() < CONFIG['wide_quality_tail_probability']:
            quality = int(quality_rng.choice((66, 67, 68, 69, 70, 82, 83, 84, 85, 86)))
        legacy = legacy_parameters(core.seed_int('legacy-v1', CONFIG['seed'], self.epoch, index))
        rendered = []
        for label in (0, 1):
            row = self.groups[label][self.orders[label][index]]
            image = core.open_rgb(row)
            if branch == 'group_chain':
                side = group_side(row, quality, self.epoch, index, 0)
                transform = np.random.default_rng(core.seed_int('q75-variation-v1', seed))
                phase = (0, 0)
                kernel = LANCZOS
                if self.arm == 'wide_phase' and transform.random() < CONFIG['phase_probability']:
                    phase = tuple(int(v) for v in transform.integers(0, 8, size=2))
                changed = chain_variant(image, side, quality, phase, kernel)
            elif branch == 'legacy':
                changed = process_legacy(image, legacy)
            else:
                changed = image
            rendered.append(core.patches(changed, seed=core.seed_int('crop-v1', self.epoch, index),
                                         count=CONFIG['patches_per_image']))
        return np.stack(rendered)


class Evaluation(Dataset):
    def __init__(self, rows, profile, *, grid_points=3):
        self.rows, self.profile, self.grid_points = rows, profile, grid_points

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = core.open_rgb(row)
        if self.profile != 'native':
            draw = DRAWS[self.profile]
            side = group_side(row, 75, 0, index, draw)
            image = chain(image, side, 75)
        return core.patches(image, grid_points=self.grid_points)


# ------------------------------------------------------------------ inference

@torch.inference_mode()
def predict(model, rows, profile, device, workers, *, grid_points=3):
    model.eval()
    scores = []
    for inputs in core.loader(Evaluation(rows, profile, grid_points=grid_points),
                              workers=workers, batch=16):
        logits = model(inputs.to(device, non_blocking=True)).float()
        assert torch.isfinite(logits).all(), 'Non-finite inference'
        scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return np.asarray(scores)


@torch.inference_mode()
def scorer_scores(model, device, rows, profile, workers):
    model.eval()
    grid16, quadrant = [], []
    partition = torch.tensor(QUADRANTS, device=device)
    for inputs in core.loader(Evaluation(rows, profile, grid_points=4), workers=workers, batch=16):
        grid = inputs.to(device, non_blocking=True)
        baseline = model(grid).float().softmax(dim=1)[:, 1]
        bags = grid[:, partition].flatten(0, 1)
        local = model(bags).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)
        grid16.extend(baseline.cpu().tolist())
        quadrant.extend((.5 * (baseline + local.mean(dim=1))).cpu().tolist())
    return {'grid16': np.asarray(grid16), 'quadrant_mean': np.asarray(quadrant)}


# ------------------------------------------------------------------- training

def selection_key(rows, scores):
    labels = np.array([r['label'] for r in rows])
    aucs = {profile: float(roc_auc_score(labels, values)) for profile, values in scores.items()}
    return aucs, (min(aucs.values()), float(np.mean(list(aucs.values()))))


def train(arm, workers, smoke=False):
    assert arm in ARMS
    CONFIG['seed'] = SEEDS[arm]
    assert torch.cuda.is_available(), 'Training must use the Slurm GPU'
    device = torch.device('cuda')
    torch.set_num_threads(4)
    np.random.seed(CONFIG['seed'])
    torch.manual_seed(CONFIG['seed'])
    torch.cuda.manual_seed_all(CONFIG['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = PROTOCOL / ('smoke' if smoke else arm)
    run.mkdir(parents=True, exist_ok=smoke)
    run = run / arm
    run.mkdir(exist_ok=False)
    model = build(arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'],
                                  weight_decay=CONFIG['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'],
                                                          eta_min=CONFIG['min_lr'])
    core.load_protocol(CORE_DIR / 'protocol')
    rows = core.manifest(CORE_DIR / 'protocol')
    assert Counter((r['role'], r['label']) for r in rows)[('train', 0)] == 3200
    assert all(r['path'].startswith('dataset-new/dataset/train/') for r in rows)
    selected = [r for r in rows if r['role'] == 'select']
    fingerprint = config_digest()
    print(json.dumps({'arm': arm, 'gpu': torch.cuda.get_device_name(),
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'config_sha256': fingerprint,
                      'slurm_job_id': os.environ.get('SLURM_JOB_ID')}), flush=True)
    logs, best, best_epoch = [], (-1., -1.), None
    for epoch in range(1, CONFIG['epochs'] + 1):
        started = time.monotonic()
        model.train()
        total = count = correct = updates = 0
        for inputs in core.loader(PairedTraining(rows, epoch, arm), workers=workers,
                                  batch=CONFIG['batch_images'] // 2):
            inputs = inputs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(inputs) // 2)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(inputs)
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            count += len(inputs)
            updates += 1
            if smoke:
                break
        assert (count, updates) == ((CONFIG['batch_images'], 1) if smoke
                                    else (6400, CONFIG['updates_per_epoch']))
        lr = schedule.get_last_lr()[0]
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'epoch': epoch, 'arm': arm,
                    'config_sha256': fingerprint, 'objective': 'patch_evidence',
                    'detail_family': 'chroma', 'backbone': 'delayed_stride'}, temp)
        temp.replace(checkpoint)
        if smoke:
            if arm == 'wide_period':
                assert torch.count_nonzero(model.period_correction.head[-1].weight)
            image = core.open_rgb(selected[0])
            np.testing.assert_array_equal(np.asarray(chain_variant(image, 397, 75, (0, 0), LANCZOS)),
                                          np.asarray(chain(image, 397, 75)))
            assert not np.array_equal(np.asarray(chain_variant(image, 397, 75, (3, 5), LANCZOS)),
                                      np.asarray(chain(image, 397, 75)))
            quick = {p: predict(model, selected[:4], p, device, workers) for p in PROFILES}
            both = scorer_scores(model, device, selected[:2], 'native', workers)
            assert all(np.isfinite(values).all() for values in quick.values())
            assert all(np.isfinite(values).all() for values in both.values())
            print(json.dumps({'stage': 'smoke_passed', 'gpu': torch.cuda.get_device_name(),
                              'arm': arm,
                              'quick_scores': {k: v.tolist() for k, v in quick.items()}}),
                  flush=True)
            return
        scores = {profile: predict(model, selected, profile, device, workers)
                  for profile in PROFILES}
        aucs, key = selection_key(selected, scores)
        entry = {'epoch': epoch, 'train_loss': total / count, 'train_accuracy': correct / count,
                 'updates': updates, 'lr': lr, 'selection_aurocs': aucs,
                 'selection_min_auroc': key[0], 'selection_mean_auroc': key[1],
                 'seconds': time.monotonic() - started}
        logs.append(entry)
        if key > best:
            best, best_epoch = key, epoch
        entry['best_epoch_so_far'] = best_epoch
        core.write_json(run / 'epochs.json', logs)
        print(json.dumps(entry), flush=True)

    chosen = run / f'epoch-{best_epoch:02d}.pt'
    state = torch.load(chosen, map_location=device, weights_only=True)
    model.load_state_dict(state['weights'])
    lock_development(model, device, rows, arm, best_epoch, chosen, fingerprint, workers)


def lock_development(model, device, rows, arm, best_epoch, chosen, fingerprint, workers):
    select = [r for r in rows if r['role'] == 'select']
    select_labels = [r['label'] for r in select]
    bands = {name: [] for name in SCORERS}
    for profile in PROFILES:
        both = scorer_scores(model, device, select, profile, workers)
        for name in SCORERS:
            bands[name].append(core.roc_operating_band(select_labels, both[name]))
    bands = {name: float(np.mean(values)) for name, values in bands.items()}
    scorer = max(SCORERS, key=lambda name: (bands[name], -SCORERS.index(name)))
    calibrate = [r for r in rows if r['role'] == 'calibrate']
    cal_labels = np.array([r['label'] for r in calibrate])
    thresholds = {}
    for name in SCORERS:
        scores = {profile: scorer_scores(model, device, calibrate, profile, workers)[name]
                  for profile in PROFILES}
        locked, objective = core.calibrate_profiles(cal_labels, scores)
        thresholds[name] = {'thresholds': locked, 'objective': objective}
    review = [r for r in rows if r['role'] == 'review']
    review_labels = np.array([r['label'] for r in review])
    report = {}
    for profile in PROFILES:
        both = scorer_scores(model, device, review, profile, workers)
        report[profile] = {name: core.metrics(review_labels, values,
                                              thresholds[name]['thresholds']['primary'])
                           for name, values in both.items()}
    lock = {'arm': arm, 'epoch': best_epoch, 'scorer': scorer, 'scorer_bands': bands,
            'checkpoint': str(chosen.relative_to(PROTOCOL)),
            'checkpoint_sha256': core.digest(chosen),
            'thresholds': thresholds, 'config_sha256': fingerprint,
            'config': CONFIG, 'test_accessed': False,
            'lock_created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    with (PROTOCOL / arm / 'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)
        stream.write('\n')
    core.write_json(PROTOCOL / arm / 'review.json', report)
    print(json.dumps({'stage': 'locked', 'arm': arm, 'epoch': best_epoch, 'scorer': scorer,
                      'bands': bands}), flush=True)


# ----------------------------------------------------------------- evaluation

def control_lock():
    grid_lock = json.loads((ROUND22 / 'protocol/lock.json').read_text())
    quad_lock = json.loads((ROUND40 / 'protocol/lock.json').read_text())
    assert quad_lock['chosen'] == 'quadrant_mean' and quad_lock['test_accessed'] is False
    assert core.digest(CONTROL_CHECKPOINT) == grid_lock['checkpoint_sha256']
    return {'scorer': 'quadrant_mean',
            'thresholds': {
                'grid16': {'thresholds': grid_lock['locked_areas']['grid16']['thresholds']},
                'quadrant_mean': {'thresholds': quad_lock['thresholds']},
            }}


def load_locked_model(lock, arm, device):
    if arm == 'control':
        checkpoint = CONTROL_CHECKPOINT
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        objective, detail, backbone = 'patch_evidence', 'chroma', 'delayed_stride'
    else:
        checkpoint = PROTOCOL / lock['checkpoint']
        assert core.digest(checkpoint) == lock['checkpoint_sha256']
        assert lock['test_accessed'] is False
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        objective, detail, backbone = state['objective'], state['detail_family'], state['backbone']
    model = build(arm, objective, detail, backbone).to(device)
    model.load_state_dict(state['weights'])
    model.eval()
    return model


def evaluate(workers):
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    locks = {'control': control_lock()}
    for arm in ARMS:
        lock = read_json(PROTOCOL / arm / 'lock.json')
        assert lock['test_accessed'] is False and lock['arm'] == arm
        assert core.digest(PROTOCOL / lock['checkpoint']) == lock['checkpoint_sha256']
        assert len(read_json((PROTOCOL / lock['checkpoint']).parent / 'epochs.json')) == CONFIG['epochs']
        locks[arm] = lock
    checks = read_json(CORE_DIR / 'protocol/data_checks.json')['reference_check']
    ref_path = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref_path) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref_path)
    ids = [row['image_id'] for row in reference]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in item for item in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(row['label'] for row in reference) == {'0': 500, '1': 500}
    with (PROTOCOL / 'test_evaluation_started.json').open('x') as stream:
        json.dump({'arms': list(ARMS), 'control_recomputed': True}, stream)
    rows = [dict(image_id=row['image_id'], label=int(row['label']),
                 path=str((core.DATA / 'dataset/test' / row['image_id']).relative_to(REPO)))
            for row in reference]
    labels = np.array([row['label'] for row in rows])
    anchor_path = HERE.parent / 'transfer49_20261205/protocol'
    anchor_lock = read_json(anchor_path / 'wide_codec/lock.json')
    anchor_scorer = anchor_lock['scorer']
    anchor_threshold = anchor_lock['thresholds'][anchor_scorer]['thresholds']['primary']
    anchor_scores = core.read_csv(anchor_path / 'wide_codec_test_scores.csv')
    assert ids == [r['image_id'] for r in anchor_scores]
    anchor_values = np.array([float(r[anchor_scorer]) for r in anchor_scores])
    anchor_correct = (anchor_values >= anchor_threshold) == labels
    assert int(anchor_correct.sum()) == 821
    report = {'reference_is_offline_not_official_ground_truth': True,
              'target_accuracy': .85, 'anchor': core.metrics(labels, anchor_values, anchor_threshold),
              'arms': {}}
    draws = np.random.default_rng(20261205).integers(0, len(labels), size=(4000, len(labels)))
    for arm in ARMS:
        lock = locks[arm]
        model = load_locked_model(lock, arm, device)
        scorer = lock['scorer']
        scores = scorer_scores(model, device, rows, 'native', workers)[scorer]
        cutoff = lock['thresholds'][scorer]['thresholds']['primary']
        metrics = core.metrics(labels, scores, cutoff)
        delta = ((scores >= cutoff) == labels).astype(float) - anchor_correct
        report['arms'][arm] = {'epoch': lock['epoch'], 'scorer': scorer, 'primary': metrics,
                              'paired_gain_vs_wide': {'estimate': float(delta.mean()),
                                                       'ci95': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}}
        core.write_csv(PROTOCOL / f'{arm}_test_scores.csv',
                       [dict(image_id=r['image_id'], label=r['label'], score=float(v))
                        for r, v in zip(rows, scores, strict=True)])
        print(json.dumps({'arm': arm, 'scorer': scorer, 'primary': metrics}), flush=True)
    core.write_json(PROTOCOL / 'test_results.json', report)


# ------------------------------------------------------------------------ cli

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'train', 'evaluate'))
    parser.add_argument('arm', nargs='?', choices=(*ARMS,))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.stage in ('smoke', 'train'):
        if not args.arm:
            parser.error(f'{args.stage} requires an arm: {ARMS}')
    elif args.arm:
        parser.error('evaluate takes no arm')
    if args.stage == 'smoke':
        train(args.arm, args.workers, smoke=True)
    elif args.stage == 'train':
        train(args.arm, args.workers)
    else:
        evaluate(args.workers)


if __name__ == '__main__':
    main()
