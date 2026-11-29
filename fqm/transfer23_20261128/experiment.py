"""Validation-only denser grid audit and training with eight crops per image."""
import argparse
from collections import Counter, defaultdict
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
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import PixelTexture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / 'dataset-new'
TRAIN_ARMS = ('eight_train_patches',)
ARMS = ('history_control', *TRAIN_ARMS)
PREVIOUS_ROUND = HERE.parent / 'transfer16_20261127'
GRID_LOCK = HERE.parent / 'transfer22_20261128' / 'protocol' / 'lock.json'
PROFILES = ('native', 'jpeg_resize', 'resize_jpeg', 'canvas_chain', 'soft_chain')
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
    branch = forced or rng.choice(('light', 'jpeg_resize', 'resize_jpeg'), p=(.20,.50,.30))
    return {'branch':str(branch),'side':int(round(512*rng.uniform(.55,1.25))),
            'kernel':int(rng.integers(3)),'quality':int(rng.integers(65,96)),
            'subsampling':int(rng.choice((0,2)))}


def initial_parameter_hash(model):
    return sha256(b''.join(name.encode()+b'\0'+p.detach().cpu().numpy().tobytes()
                          for name,p in model.named_parameters() if not name.startswith(('grid_projection.', 'evidence_', 'detail_projection.')))).hexdigest()


def process(image, params):
    branch = params['branch']
    if branch == 'light':
        return image
    if branch in ('canvas_chain', 'soft_chain'):
        # Validation-only profiles: JPEG + down/up history, ending on the actual 512px canvas.
        if branch == 'soft_chain':
            image = image.filter(ImageFilter.GaussianBlur(radius=.6))
        image = jpeg(image, params['quality'], params['subsampling'])
        image = image.resize((params['side'], params['side']), KERNELS[params['kernel']])
        if branch == 'canvas_chain':
            image = jpeg(image, 92, 0)
        return image.resize((512, 512), Image.Resampling.LANCZOS)
    def resize(x):
        return x.resize((params['side'], params['side']), KERNELS[params['kernel']])
    def compress(x):
        return jpeg(x, params['quality'], params['subsampling'])
    if branch == 'jpeg_resize':
        return resize(compress(image))
    if branch == 'resize_jpeg':
        return compress(resize(image))
    raise ValueError(params)


def open_rgb(row):
    with Image.open(REPO / row['path']) as opened:
        if opened.size != (512, 512) or opened.mode != 'RGB' or opened.format != 'PNG':
            raise ValueError(f"Expected new 512 RGB PNG: {row['image_id']}")
        return opened.copy()


def patches(image, seed=None, count=4, *, grid_points=4):
    array = np.asarray(image)
    height, width = array.shape[:2]
    if min(height, width) < 128:
        raise ValueError('Processing must preserve a native 128px patch')
    if seed is None:
        axes = np.linspace(0., 1., grid_points)
        positions = [(round(y * (height - 128)), round(x * (width - 128))) for y in axes for x in axes]
    else:
        rng = np.random.default_rng(seed)
        if rng.random() < .5:
            array = array[:, ::-1]
        if rng.random() < .5:
            array = array[::-1]
        positions = [(int(rng.integers(height - 127)), int(rng.integers(width - 127)))
                     for _ in range(count)]
    return np.stack([array[y:y+128, x:x+128].transpose(2, 0, 1) for y, x in positions]).copy()


def manifest(protocol):
    rows = read_csv(protocol / 'manifest.csv')
    for row in rows:
        for field in ('label', 'sharp_reverse'):
            row[field] = int(row[field])
        row['laplacian'] = float(row['laplacian'])
    return rows


def reuse_control(protocol):
    import shutil

    config = load_protocol(protocol)
    parent = PREVIOUS_ROUND / 'protocol'
    old_config = json.loads((parent / 'protocol.json').read_text())
    assert digest(parent / 'protocol.json') == config['previous_protocol_sha256']
    shared = (
        'seed', 'epochs', 'batch_images', 'patches_per_image', 'patch_side', 'updates_per_epoch',
        'lr', 'min_lr', 'weight_decay', 'amp', 'additional_operating_points',
        'stress_profiles', 'selection', 'calibration', 'auxiliary_calibration', 'data_sha256',
        'augmentation',
    )
    for key in shared:
        assert config[key] == old_config[key], key
    source = parent / 'delayed_stride'
    lock = json.loads((source / 'lock.json').read_text())
    assert lock['protocol_sha256'] == digest(parent / 'protocol.json')
    checkpoint = parent / lock['checkpoint']
    assert digest(checkpoint) == lock['checkpoint_sha256']
    assert digest(GRID_LOCK) == config['grid16_lock_sha256']
    grid_lock = json.loads(GRID_LOCK.read_text())
    assert grid_lock['checkpoint_sha256'] == lock['checkpoint_sha256']
    assert grid_lock['calibration_images'] == 400 and grid_lock['calibration_role'] == 'calibrate'
    assert grid_lock['locked_areas']['grid9']['thresholds'] == lock['thresholds']
    assert grid_lock['locked_areas']['grid16']['grid_points'] == config['inference_grid_points']
    logs = json.loads((source / 'epochs.json').read_text())
    assert len(logs) == config['epochs'] and all(
        item['updates'] == config['updates_per_epoch'] for item in logs
    )
    torch.manual_seed(config['seed'])
    fresh = PixelTexture(objective=lock['objective'], detail_family=lock['detail_family'], backbone=lock['backbone'])
    state_hash = sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in fresh.state_dict().values())).hexdigest()
    assert state_hash == lock['initial_weights_sha256']
    assert initial_parameter_hash(fresh) == config['initial_parameter_sha256']
    output = protocol / 'history_control'
    output.mkdir()
    shutil.copyfile(checkpoint, output / checkpoint.name)
    assert digest(output / checkpoint.name) == lock['checkpoint_sha256']
    lock.update(arm='history_control',
                inference=config['inference'],
                thresholds=grid_lock['locked_areas']['grid16']['thresholds'],
                calibration_objective=grid_lock['calibration_objective'],
                grid16_lock_sha256=config['grid16_lock_sha256'],
                checkpoint=str((output / checkpoint.name).relative_to(protocol)),
                reused_from_lock_sha256=digest(source / 'lock.json'),
                original_checkpoint_protocol_sha256=lock['protocol_sha256'],
                protocol_sha256=digest(protocol / 'protocol.json'), reused_without_reselection=True, training_seed=config['seed'], codec_probe=False,
                normalization=lock['normalization'],
                initial_parameter_sha256=config['initial_parameter_sha256'])
    with (output / 'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)


def load_protocol(protocol):
    config = json.loads((protocol / 'protocol.json').read_text())
    assert config['data_sha256'] == digest(protocol / 'manifest.csv')
    assert config['data_checks_sha256'] == digest(protocol / 'data_checks.json')
    for filename, fingerprint in config['code_sha256'].items():
        assert digest(HERE / filename) == fingerprint, f'Frozen code changed: {filename}'
    return config


class PairedTraining(Dataset):
    def __init__(self, rows, epoch, config):
        self.groups = [[r for r in rows if r['role'] == 'train' and r['label'] == label] for label in (0, 1)]
        assert all(len(group) == 3200 for group in self.groups)
        rng = np.random.default_rng(seed_int('order-v1', config['seed'], epoch))
        self.orders = [rng.permutation(3200) for _ in (0, 1)]
        self.epoch, self.config = epoch, config

    def __len__(self):
        return 3200

    def __getitem__(self, index):
        seed = seed_int('train-processing-v1', self.config['seed'], self.epoch, index)
        params = parameters(seed)
        # Exactly the same processing/crop draws for one real and one fake.
        rendered = []
        for label in (0, 1):
            row = self.groups[label][self.orders[label][index]]
            changed = process(open_rgb(row), params)
            rendered.append(patches(changed, seed=seed_int('crop-v1', self.epoch, index),
                                    count=self.config['training_patch_count']))
        return np.stack(rendered)


class Evaluation(Dataset):
    def __init__(self, rows, profile, config, *, grid_points=4):
        self.rows, self.profile, self.config = rows, profile, config
        self.grid_points = grid_points

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = open_rgb(self.rows[index])
        if self.profile != 'native':
            image = process(image, self.config['stress_profiles'][self.profile])
        return patches(image, grid_points=self.grid_points)


def loader(dataset, workers=6, batch=32):
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(42))


@torch.inference_mode()
def predict(model, rows, profile, config, device, workers=6, *, grid_points=None):
    model.eval()
    scores = []
    points = config['inference_grid_points'] if grid_points is None else grid_points
    dataset = Evaluation(rows, profile, config, grid_points=points)
    for inputs in loader(dataset, workers=workers, batch=16):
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


def calibrate_profiles(labels, scores):
    labels = np.asarray(labels)
    assert len(set(labels.tolist())) == 2
    concatenated = np.concatenate(list(scores.values()))
    candidates = np.r_[0., np.unique(concatenated), np.nextafter(concatenated.max(), np.inf), 1.]
    # Vectorized predictions over roughly 2000 candidates x 5 x 400 samples.
    risks = []
    for values in scores.values():
        predicted = values[None, :] >= candidates[:, None]
        balanced = .5 * (np.mean(~predicted[:, labels == 0], axis=1) + np.mean(predicted[:, labels == 1], axis=1))
        risks.append(balanced)
    risks = np.stack(risks, axis=1)
    best = max(range(len(candidates)), key=lambda i: (float(risks[i].min()), float(risks[i].mean()),
                                                    -abs(float(candidates[i])-.5), float(candidates[i])))
    native = scores['native']
    native_index = max(range(len(candidates)), key=lambda i: (float(np.mean((native >= candidates[i]) == labels)),
                         -abs(float(candidates[i])-.5), float(candidates[i])))
    thresholds = {'primary': float(candidates[best]), 'native_only': float(candidates[native_index])}
    for target in (.8, .9):
        thresholds[f'real_{int(target*100)}'] = max(threshold_for_real(labels, values, target) for values in scores.values())
    return thresholds, {'worst_profile_balanced_accuracy': float(risks[best].min()),
                         'mean_profile_balanced_accuracy': float(risks[best].mean()),
                         'by_profile': dict(zip(scores, risks[best].tolist()))}


def roc_operating_band(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    real_recall = np.linspace(.75, .85, 21)
    return float(np.interp(1 - real_recall, fpr, tpr).mean())


def train(protocol, arm, workers, smoke=False):
    config = load_protocol(protocol)
    assert arm in TRAIN_ARMS
    spec = config['training_arms'][arm]
    config['seed'] = spec['seed']
    run = protocol / ('smoke' if smoke else arm)
    if smoke:
        run.mkdir(exist_ok=True)
        run = run / arm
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
    normalization = 'batch'
    model = PixelTexture(objective=config['candidate'], detail_family=config['detail_family'], backbone=spec['backbone'], codec_probe=spec['codec_probe']).to(device)
    parameter_hash=initial_parameter_hash(model)
    assert parameter_hash == spec['initial_parameter_sha256']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'],
                                                        eta_min=config['min_lr'])
    rows = manifest(protocol)
    selected = [r for r in rows if r['role'] == 'select']
    best, best_epoch, logs = (-1., -1.), None, []
    initial_hash = sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    assert initial_hash == spec['initial_weights_sha256']
    print(json.dumps({'arm': arm, 'gpu': torch.cuda.get_device_name(), 'initial_weights_sha256': initial_hash,
                      'parameters': sum(p.numel() for p in model.parameters()), 'torch': torch.__version__,
                      'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'config': config}), flush=True)
    for epoch in range(1, config['epochs'] + 1):
        started = time.monotonic()
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        total, count, correct, updates = 0., 0, 0, 0
        dataset = PairedTraining(rows, epoch, config)
        pairs = config['batch_images'] // 2
        for inputs in loader(dataset, workers=workers, batch=pairs):
            inputs = inputs.flatten(0, 1).to(device, non_blocking=True)
            assert inputs.shape[1] == config['training_patch_count']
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
            if smoke:
                break
        assert (count, updates) == ((config['batch_images'], 1) if smoke else (6400, config['updates_per_epoch']))
        lr = schedule.get_last_lr()[0]
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': schedule.state_dict(), 'epoch': epoch, 'arm': arm,
                    'initial_weights_sha256': initial_hash, 'protocol_sha256': digest(protocol / 'protocol.json'),
                    'normalization': normalization, 'objective': config['candidate'], 'detail_family': config['detail_family'], 'backbone': spec['backbone'], 'training_seed': spec['seed'], 'codec_probe': spec['codec_probe'],
                    'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state()}, temp)
        temp.replace(checkpoint)
        if smoke:
            check_gpu_checkpoint(model, checkpoint, selected[:2], config, device, workers)
            return
        scores = {profile: predict(model, selected, profile, config, device, workers) for profile in PROFILES}
        aucs, key = select_checkpoint_metrics(selected, scores)
        entry = {'epoch': epoch, 'train_loss': total/count, 'train_accuracy': correct/count,
                 'updates': updates, 'lr': lr, 'training_peak_cuda_bytes': torch.cuda.max_memory_allocated(device), 'selection_aurocs': aucs, 'selection_min_auroc': key[0],
                 'seconds': time.monotonic() - started,
                 'native_diagnostics': breakdown(selected, scores['native'], .5),
                 'gradient_norm_last': float(norm), 'evidence_gain': float(model.evidence_gain.detach().tanh())}
        entry['selection_operating_band_fake_recall'] = {
            profile: roc_operating_band([r['label'] for r in selected], value)
            for profile, value in scores.items()
        }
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
    calibration_scores = {profile: predict(model, calibration, profile, config, device, workers) for profile in PROFILES}
    thresholds, calibration_objective = calibrate_profiles(labels, calibration_scores)
    scores = calibration_scores['native']
    lock = {'normalization':normalization,'initial_parameter_sha256':parameter_hash,
            'objective': config['candidate'], 'detail_family': config['detail_family'], 'backbone': spec['backbone'], 'training_seed': spec['seed'], 'codec_probe': spec['codec_probe'], 'arm': arm, 'epoch': best_epoch, 'checkpoint': str(chosen.relative_to(protocol)),
            'checkpoint_sha256': digest(chosen), 'thresholds': thresholds,
            'inference': config['inference'], 'protocol_sha256': digest(protocol / 'protocol.json'),
            'initial_weights_sha256': initial_hash, 'selected_on': 'select_only',
            'calibrated_on': 'calibrate_only', 'calibration_objective': calibration_objective, 'test_accessed': False,
            'lock_created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    # Exclusive creation makes the deployment decision immutable within this run.
    with (run / 'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)
        stream.write('\n')
    calibration_report = {profile: {name: breakdown(calibration, value, t) for name, t in thresholds.items()}
                          for profile, value in calibration_scores.items()}
    write_json(run / 'calibration.json', calibration_report)
    review = [r for r in rows if r['role'] == 'review']
    review_report = {}
    for profile in PROFILES:
        scores = predict(model, review, profile, config, device, workers)
        review_report[profile] = {name: breakdown(review, scores, t) for name, t in thresholds.items()}
        review_report[profile]['operating_band_fake_recall'] = roc_operating_band([r['label'] for r in review], scores)
        write_csv(run / f'review_{profile}_scores.csv', [dict(image_id=r['image_id'], label=r['label'],
                                                           source=r['source'], score=float(s))
                                                       for r, s in zip(review, scores)])
    write_json(run / 'review.json', review_report)
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock,
                      'review_native': review_report['native']['primary']['all']}), flush=True)


def evaluate(protocol, workers):
    config = load_protocol(protocol)
    checks = json.loads((protocol / 'data_checks.json').read_text())['reference_check']
    assert config['data_checks_sha256'] == digest(protocol / 'data_checks.json')
    # Verify all locked arms before accessing any test pixels or reference labels.
    locks = {}
    for arm in ARMS:
        locks[arm] = json.loads((protocol / arm / 'lock.json').read_text())
        assert locks[arm]['protocol_sha256'] == digest(protocol / 'protocol.json')
        assert digest(protocol / locks[arm]['checkpoint']) == locks[arm]['checkpoint_sha256']
        assert locks[arm]['inference'] == config['inference']
    for arm, lock in locks.items():
        spec = config['training_arms'][arm]
        assert lock['arm'] == arm and lock['backbone'] == spec['backbone']
        assert lock['training_seed'] == spec['seed']
        assert lock['codec_probe'] == spec['codec_probe']
        assert lock['normalization'] == 'batch'
        assert lock['objective'] == config['candidate']
        assert lock['detail_family'] == config['detail_family']
        assert lock['initial_parameter_sha256'] == spec['initial_parameter_sha256']
        assert lock['initial_weights_sha256'] == spec['initial_weights_sha256']
    assert not (protocol / 'test_evaluation_started.json').exists(), 'Test evaluation already started'
    write_json(protocol / 'test_evaluation_started.json', {'locks': locks, 'selection_after_test_forbidden': True})
    reference_path = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    assert digest(reference_path) == checks['reference_sha256']
    assert digest(DATA / 'sample_submission.csv') == checks['template_sha256']
    template = read_csv(DATA / 'sample_submission.csv')
    reference = read_csv(reference_path)
    assert len(reference) == len({r['image_id'] for r in reference}) == 1000
    assert [r['image_id'] for r in template] == [r['image_id'] for r in reference]
    assert Counter(r['label'] for r in reference) == {'0': 500, '1': 500}
    rows = [{'image_id': r['image_id'], 'path': str((DATA / 'dataset/test' / r['image_id']).relative_to(REPO)),
             'label': int(r['label'])} for r in reference]
    labels = np.array([r['label'] for r in rows])
    device = torch.device('cuda')
    torch.set_num_threads(4)
    report = {'reference_is_offline_not_official_ground_truth': True, 'target_accuracy': .8, 'arms': {}}
    all_scores = {}
    for arm in ARMS:
        model = PixelTexture(normalization=locks[arm]['normalization'], objective=locks[arm]['objective'],
                             detail_family=locks[arm]['detail_family'], backbone=locks[arm]['backbone'],
                             codec_probe=locks[arm]['codec_probe']).to(device)
        state = torch.load(protocol / locks[arm]['checkpoint'], map_location=device, weights_only=True)
        expected_protocol = locks[arm].get('original_checkpoint_protocol_sha256', locks[arm]['protocol_sha256'])
        assert state['protocol_sha256'] == expected_protocol
        assert state['objective'] == locks[arm]['objective']
        assert state['epoch'] == locks[arm]['epoch']
        assert state['detail_family'] == locks[arm]['detail_family']
        assert state['backbone'] == locks[arm]['backbone']
        assert state.get('codec_probe', False) == locks[arm]['codec_probe']
        if arm in TRAIN_ARMS:
            assert state['arm'] == arm and state['training_seed'] == locks[arm]['training_seed']
        else:
            assert state['arm'] == 'delayed_stride'
        model.load_state_dict(state['weights'])
        scores = predict(model, rows, 'native', config, device, workers)
        all_scores[arm] = scores
        result = {name: metrics(labels, scores, threshold) for name, threshold in locks[arm]['thresholds'].items()}
        result['argmax'] = metrics(labels, scores, np.nextafter(.5, np.inf))
        result['argmax'].update(threshold=.5, fake_operator='>', ties_at_half=int(np.count_nonzero(scores == .5)))
        # Descriptive ROC metrics permit comparison at the same real recall.
        # No test-derived threshold is retained or applied to model predictions.
        fpr, tpr, _ = roc_curve(labels, scores)
        result['roc_fake_recall_at_real_recall'] = {
            str(target): float(np.interp(1-target, fpr, tpr)) for target in (.8, .9)}
        result['operating_band_fake_recall'] = roc_operating_band(labels, scores)
        result['gap_to_target_percentage_points'] = (.8 - result['primary']['accuracy']) * 100
        result['lock_sha256'] = digest(protocol / arm / 'lock.json')
        report['arms'][arm] = result
        write_csv(protocol / arm / 'test_scores.csv', [dict(image_id=r['image_id'], label=r['label'], score=float(s),
                                                         prediction=int(s >= locks[arm]['thresholds']['primary']))
                                                     for r, s in zip(rows, scores)])
        print(json.dumps({'arm': arm, **result}), flush=True)
    correct = {arm: ((all_scores[arm] >= locks[arm]['thresholds']['primary']) == labels).astype(float)
               for arm in ARMS}
    rng = np.random.default_rng(20261127)
    indices = rng.integers(0, len(labels), size=(4000, len(labels)))
    contrasts = {'eight_train_patches': correct['eight_train_patches'] - correct['history_control']}
    report['paired_accuracy_gain'] = {}
    for name, delta in contrasts.items():
        interval = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
        report['paired_accuracy_gain'][name] = {'estimate': float(delta.mean()), 'bootstrap_95_interval': interval}
    write_json(protocol / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def check_gpu_checkpoint(model, checkpoint, examples, config, device, workers):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    before = {p: predict(model, examples, p, config, device, workers) for p in PROFILES}
    reloaded = PixelTexture(objective=state['objective'], detail_family=state['detail_family'],
                            backbone=state['backbone'], codec_probe=state['codec_probe']).to(device)
    assert torch.count_nonzero(state['weights']['detail_projection.2.weight']), 'Detail projection did not update'
    assert torch.count_nonzero(state['weights']['grid_projection.2.weight']), 'Grid projection did not update'
    if state['objective'] == 'patch_evidence':
        assert state['weights']['evidence_gain'].abs() > 0, 'Patch-evidence contribution did not update'
    reloaded.load_state_dict(state['weights'])
    after = {p: predict(reloaded, examples, p, config, device, workers) for p in PROFILES}
    for profile in PROFILES:
        np.testing.assert_array_equal(before[profile], after[profile])
    print(json.dumps({'status': 'gpu_smoke_passed', 'gpu': torch.cuda.get_device_name(),
                      'backbone': state['backbone'], 'arm': state['arm'],
                      'training_patches': config['training_patch_count'],
                      'inference_patches': config['inference_grid_points'] ** 2,
                      'peak_cuda_bytes': torch.cuda.max_memory_allocated(device), 'seed': state['training_seed'], 'checkpoint': str(checkpoint), 'profiles': list(after)}), flush=True)


def grid_audit(protocol, workers, smoke=False):
    config = load_protocol(protocol)
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    torch.set_num_threads(4)
    lock = json.loads((protocol / 'history_control' / 'lock.json').read_text())
    checkpoint = protocol / lock['checkpoint']
    assert digest(checkpoint) == lock['checkpoint_sha256']
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state['protocol_sha256'] == lock['original_checkpoint_protocol_sha256']
    model = PixelTexture(objective=lock['objective'], detail_family=lock['detail_family'],
                         backbone=lock['backbone']).to(device)
    model.load_state_dict(state['weights'])
    rows = manifest(protocol)
    settings = config['grid_audit']
    report = {'checkpoint_sha256': lock['checkpoint_sha256'],
              'threshold_source': 'original 16-crop lock; same threshold is descriptive',
              'test_accessed': False, 'roles': {}}
    for role in settings['roles']:
        subset = [r for r in rows if r['role'] == role]
        if smoke:
            subset = [r for r in subset if r['label'] == 0][:8] + [
                r for r in subset if r['label'] == 1][:8]
        labels = np.array([r['label'] for r in subset])
        report['roles'][role] = {}
        profiles = ('native',) if smoke else settings['profiles']
        for points in settings['grid_points']:
            stats = {}
            for profile in profiles:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                began = time.monotonic()
                scores = predict(model, subset, profile, config, device, workers, grid_points=points)
                torch.cuda.synchronize(device)
                seconds = time.monotonic() - began
                fpr, tpr, _ = roc_curve(labels, scores)
                stats[profile] = {
                    **metrics(labels, scores, lock['thresholds']['primary']),
                    'operating_band_fake_recall': roc_operating_band(labels, scores),
                    'fake_recall_at_real_80': float(np.interp(.2, fpr, tpr)),
                    'seconds': seconds,
                    'peak_cuda_bytes': torch.cuda.max_memory_allocated(device),
                }
            report['roles'][role][str(points ** 2)] = stats
    name = 'grid_audit_smoke.json' if smoke else 'grid_audit.json'
    write_json(protocol / name, report)
    print(json.dumps({'stage': 'grid_audit_smoke_passed' if smoke else 'grid_audit_complete',
                      'file': str(protocol / name), 'test_accessed': False}), flush=True)


def freeze(protocol):
    previous = PREVIOUS_ROUND / 'protocol'
    source = previous / 'protocol.json'
    config = json.loads(source.read_text())
    for key, filename in (('data_sha256', 'manifest.csv'), ('data_checks_sha256', 'data_checks.json')):
        assert digest(protocol / filename) == config[key]
    checks = json.loads((protocol / 'data_checks.json').read_text())
    assert digest(DATA / 'train_val.csv') == checks['original_split_sha256']
    rows = manifest(protocol)
    assert len({r['image_id'] for r in rows}) == len(rows) == 8000
    assert Counter(r['role'] for r in rows) == {'train': 6400, 'select': 800, 'calibrate': 400, 'review': 400}
    torch.manual_seed(config['seed'])
    assert initial_parameter_hash(PixelTexture(objective='patch_evidence')) == config['initial_parameter_sha256']
    assert config['detail_family'] == 'chroma'
    for name in ('grid_statistics.py', 'texture_statistics.py'):
        assert digest(HERE / name) == config['code_sha256'][name]
    old_backbones = config.pop('backbones')
    plans = {'history_control': False, 'eight_train_patches': False}
    assert config['seed'] == 42
    specs = {}
    for arm, probe in plans.items():
        torch.manual_seed(config['seed'])
        model = PixelTexture(objective=config['candidate'], detail_family=config['detail_family'],
                             backbone='delayed_stride', codec_probe=probe)
        specs[arm] = {
            'backbone': 'delayed_stride',
            'seed': config['seed'],
            'codec_probe': probe,
            'initial_parameter_sha256': initial_parameter_hash(model),
            'initial_weights_sha256': sha256(b''.join(
                v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest(),
            'parameters': sum(p.numel() for p in model.parameters()),
        }
    assert all(specs['eight_train_patches'][key] == specs['history_control'][key]
               for key in ('initial_parameter_sha256', 'initial_weights_sha256', 'parameters'))
    assert config['patches_per_image'] == 4
    config['training_patch_count'] = 8
    config['inference_grid_points'] = 4
    config['inference']['patches'] = 'fixed 4x4 grid of 128px raw RGB patches'
    config['grid16_lock_sha256'] = digest(GRID_LOCK)
    config['grid_audit'] = {'grid_points': [4, 5], 'roles': ['select', 'review'], 'profiles': list(PROFILES)}
    assert all(specs['history_control'][key] == value for key, value in old_backbones['delayed_stride'].items())
    config['training_arms'] = specs
    config.update(
        candidate='patch_evidence',
        launch_policy='direct full training',
        previous_protocol_sha256=digest(source),
        control_reuse='round 16 locked delayed-stride weights and round 22 locked grid16 thresholds',
        code_sha256={name: digest(HERE / name) for name in (
            'experiment.py', 'model.py', 'grid_statistics.py', 'texture_statistics.py', 'job.sbatch',
        )},
    )
    with (protocol / 'protocol.json').open('x') as stream:
        json.dump(config, stream, indent=2)
        stream.write('\n')
    reuse_control(protocol)
    print(json.dumps({'status': 'frozen', 'protocol_sha256': digest(protocol / 'protocol.json')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'train', 'evaluate', 'grid-audit'))
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke and args.command not in ('train', 'grid-audit'):
        parser.error('--smoke applies only to train and grid-audit')
    if args.command == 'freeze':
        freeze(args.protocol)
    elif args.command == 'train':
        train(args.protocol, 'eight_train_patches', args.workers, smoke=args.smoke)
    elif args.command == 'grid-audit':
        grid_audit(args.protocol, args.workers, smoke=args.smoke)
    else:
        evaluate(args.protocol, args.workers)


if __name__ == '__main__':
    main()
