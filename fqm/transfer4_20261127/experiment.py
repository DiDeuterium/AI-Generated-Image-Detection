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
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import PixelTexture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / 'dataset-new'
ARMS = ('history_control', 'candidate')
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





def render_training(image, params, arm):
    return process(image, params)


def initial_parameter_hash(model):
    return sha256(b''.join(name.encode()+b'\0'+p.detach().cpu().numpy().tobytes()
                          for name,p in model.named_parameters())).hexdigest()


def selected_normalization(protocol, config):
    decision = json.loads((protocol/'decision.json').read_text())
    assert decision['status']=='train_candidate'
    assert decision['protocol_sha256']==digest(protocol/'protocol.json')
    assert decision['selected_normalization'] in config['source_probe']['candidates']
    return decision['selected_normalization']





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
    import shutil
    parent=REPO/'fqm/transfer2_20261127/protocol'
    output.mkdir(parents=True,exist_ok=False)
    for name in ('manifest.csv','train_mapping_corrected.csv','data_checks.json'):
        shutil.copyfile(parent/name,output/name)
    checks=json.loads((output/'data_checks.json').read_text())
    assert digest(output/'manifest.csv')==checks['manifest_sha256']
    assert digest(DATA/'train_val.csv')==checks['original_split_sha256']
    assert digest(REPO/'fqm/submissions/exp-new-id-mapped-20261125.csv')==checks['reference_check']['reference_sha256']
    assert digest(DATA/'sample_submission.csv')==checks['reference_check']['template_sha256']
    audit=json.loads((HERE/'training_audit.json').read_text())
    assert audit['scope']=='labeled_8000_only_no_test'
    assert not audit['pixel_exact_cross_train_val']
    rows=manifest(output)
    groups={'w500_fake256':['real_w500','fake_native_256'],
            'mid_fake512':['real_mid','fake_native_512'],
            'small_large_fake128_1024':['real_small','real_large','fake_native_128','fake_native_1024']}
    folds={}
    training={r['image_id'] for r in rows if r['role']=='train'}
    for name,sources in groups.items():
        held=[r['image_id'] for r in rows if r['role']=='train' and r['source'] in sources]
        fit=sorted(training-set(held))
        assert not (set(fit)&set(held)) and set(fit)|set(held)==training
        folds[name]={'held_sources':sources,'fit_ids':fit,'heldout_ids':held}
    write_json(output/'source_folds.json',folds)
    write_json(output/'provenance.json',{'parent_protocol_sha256':digest(parent/'protocol.json'),
        'all_roles_preserved':True,'source_probes_use_only_original_training_6400':True,
        'review_previously_reported':True,'training_audit_sha256':digest(HERE/'training_audit.json')})
    print(json.dumps({'roles':dict(Counter(r['role'] for r in rows)),
                     'source_folds':{k:{'fit':len(v['fit_ids']),'held':len(v['heldout_ids'])} for k,v in folds.items()}}),flush=True)





def manifest(protocol):
    rows = read_csv(protocol / 'manifest.csv')
    for row in rows:
        for field in ('label', 'sharp_reverse'):
            row[field] = int(row[field])
        row['laplacian'] = float(row['laplacian'])
    return rows


def preflight(protocol,pairs=256):
    audit=json.loads((HERE/'training_audit.json').read_text())
    assert not audit['pixel_exact_cross_train_val']
    result={'gate':{'passed':True},'scope':'labeled_data_only',
            'exact_duplicate_groups':len(audit['pixel_exact_duplicate_groups']),
            'near_duplicate_candidates':len(audit['near_duplicate_candidates']),
            'pixel_feature_probe':audit['pixel_feature_probe']}
    write_json(protocol/'preflight.json',result)
    print(json.dumps(result),flush=True)





def freeze(protocol):
    assert json.loads((protocol/'preflight.json').read_text())['gate']['passed']
    parent_path=REPO/'fqm/transfer2_20261127/protocol/protocol.json'
    parent=json.loads(parent_path.read_text())
    shared=('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
            'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
            'calibration','auxiliary_calibration')
    config={key:parent[key] for key in shared}
    config['augmentation']=parent['augmentation']
    config['source_probe']={'normalizations':['batch','group1','group8'],'candidates':['group1','group8'],
        'epochs_per_fold':6,'updates_per_epoch':100,'pairs_per_epoch':1600,
        'checkpoint_selection':'fixed last epoch; no heldout epoch search',
        'selection_metric':'source-heldout native AUROC; maximize worst fold, tie mean then group1',
        'gate':{'max_fold_auc_drop':.05,'mean_gain_option':.02,'worst_drop_allowance':.01,
                'worst_gain_option':.02,'mean_drop_allowance':.005},
        'gate_logic':'(mean gain >=.02 and worst drop <=.01) OR (worst gain >=.02 and mean drop <=.005), with every fold drop <=.05',
        'no_gate_pass':'skip full training and skip all new test evaluation'}
    torch.manual_seed(config['seed'])
    config['initial_parameter_sha256']=initial_parameter_hash(PixelTexture(normalization='batch'))
    config.update(data_sha256=digest(protocol/'manifest.csv'),preflight_sha256=digest(protocol/'preflight.json'),
        source_folds_sha256=digest(protocol/'source_folds.json'),
        code_sha256={p.name:digest(p) for p in (HERE/'experiment.py',HERE/'model.py',HERE/'source_probe.py')},
        parent_protocol_sha256=digest(parent_path),parent_model_sha256=parent['code_sha256']['model.py'],
        control_reuse='parent history_control; no reselection; batch variant must match old model exactly')
    write_json(protocol/'protocol.json',config)
    print(json.dumps(config,indent=2),flush=True)



def reuse_control(protocol):
    import shutil
    config=load_protocol(protocol)
    parent=REPO/'fqm/transfer2_20261127/protocol'
    old_config=json.loads((parent/'protocol.json').read_text())
    shared=('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
            'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
            'calibration','auxiliary_calibration','data_sha256','augmentation')
    for key in shared:assert config[key]==old_config[key],key
    assert digest(parent/'protocol.json')==config['parent_protocol_sha256']
    source=parent/'history_control'
    lock=json.loads((source/'lock.json').read_text())
    assert digest(parent/lock['checkpoint'])==lock['checkpoint_sha256']
    torch.manual_seed(config['seed'])
    fresh=PixelTexture(normalization='batch')
    state_hash=sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in fresh.state_dict().values())).hexdigest()
    assert state_hash==lock['initial_weights_sha256']
    assert initial_parameter_hash(fresh)==config['initial_parameter_sha256']
    weights=list(source.glob('epoch-*.pt'))
    logs=json.loads((source/'epochs.json').read_text())
    assert len(weights)==len(logs)==24 and sum(r['updates'] for r in logs)==4800
    output=protocol/'history_control';output.mkdir(exist_ok=False)
    for path in [*weights,source/'epochs.json',source/'calibration.json',source/'review.json',*source.glob('review_*_scores.csv')]:
        shutil.copyfile(path,output/path.name)
    lock.update(reused_from_lock_sha256=digest(source/'lock.json'),original_checkpoint_protocol_sha256=lock['protocol_sha256'],
        protocol_sha256=digest(protocol/'protocol.json'),reused_without_reselection=True,normalization='batch',
        initial_parameter_sha256=config['initial_parameter_sha256'])
    with (output/'lock.json').open('x') as stream:json.dump(lock,stream,indent=2)
    print(json.dumps({'control_reuse':'PASS','weights':24,'normalization':'batch'}),flush=True)


def finalize(protocol,workers):
    from source_probe import choose
    decision=choose(protocol)
    if decision['status']!='train_candidate':
        print(json.dumps(decision),flush=True)
        return
    # No diagnostic weights are loaded: train() initializes a fresh model on all 6400 images.
    train(protocol,'candidate',workers)





def load_protocol(protocol):
    config = json.loads((protocol / 'protocol.json').read_text())
    assert config['data_sha256'] == digest(protocol / 'manifest.csv')
    assert config['preflight_sha256'] == digest(protocol / 'preflight.json')
    assert config['source_folds_sha256'] == digest(protocol / 'source_folds.json')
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
        # Exactly the same processing/crop draws for one real and one fake.
        rendered = []
        for label in (0, 1):
            row = self.groups[label][self.orders[label][index]]
            changed = render_training(open_rgb(row), params, self.arm)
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
    normalization = 'batch' if arm=='history_control' else selected_normalization(protocol,config)
    model = PixelTexture(normalization=normalization).to(device)
    parameter_hash=initial_parameter_hash(model)
    assert parameter_hash==config['initial_parameter_sha256']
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
                    'normalization':normalization,'decision_sha256':digest(protocol/'decision.json'),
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
    calibration_scores = {profile: predict(model, calibration, profile, config, device, workers) for profile in PROFILES}
    thresholds, calibration_objective = calibrate_profiles(labels, calibration_scores)
    scores = calibration_scores['native']
    lock = {'normalization':normalization,'initial_parameter_sha256':parameter_hash,
            'decision_sha256':digest(protocol/'decision.json'), 'arm': arm, 'epoch': best_epoch, 'checkpoint': str(chosen.relative_to(protocol)),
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
        write_csv(run / f'review_{profile}_scores.csv', [dict(image_id=r['image_id'], label=r['label'],
                                                           source=r['source'], score=float(s))
                                                       for r, s in zip(review, scores)])
    write_json(run / 'review.json', review_report)
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock,
                      'review_native': review_report['native']['primary']['all']}), flush=True)


def evaluate(protocol, workers):
    config = load_protocol(protocol)
    decision=json.loads((protocol/'decision.json').read_text())
    assert decision['protocol_sha256']==digest(protocol/'protocol.json')
    if decision['status']!='train_candidate':
        report={'status':'skipped','reason':'No candidate met preregistered train-only source-transfer gate',
                'test_images_read':False,'reference_labels_read':False,'decision':decision}
        write_json(protocol/'evaluation_skipped.json',report)
        print(json.dumps(report),flush=True)
        return
    checks = json.loads((protocol / 'data_checks.json').read_text())['reference_check']
    # Validate BOTH deployment locks before reading any test pixels or reference labels.
    locks = {}
    for arm in ARMS:
        locks[arm] = json.loads((protocol / arm / 'lock.json').read_text())
        assert locks[arm]['protocol_sha256'] == digest(protocol / 'protocol.json')
        assert digest(protocol / locks[arm]['checkpoint']) == locks[arm]['checkpoint_sha256']
        assert locks[arm]['inference'] == config['inference']
    assert len({lock['initial_parameter_sha256'] for lock in locks.values()})==1
    assert locks['candidate']['decision_sha256']==digest(protocol/'decision.json')
    assert locks['candidate']['normalization']==decision['selected_normalization']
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
        model = PixelTexture(normalization=locks[arm]['normalization']).to(device)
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
    delta = correct['candidate'].astype(float) - correct['history_control'].astype(float)
    rng = np.random.default_rng(20261127)
    boot = np.mean(delta[rng.integers(0, len(delta), size=(4000, len(delta)))], axis=1)
    report['paired_accuracy_gain'] = {'estimate': float(delta.mean()), 'bootstrap_95_interval': np.quantile(boot, [.025, .975]).tolist()}
    write_json(protocol / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def smoke(protocol):
    config = load_protocol(protocol)
    torch.set_num_threads(4)
    rows = manifest(protocol)
    first = PairedTraining(rows, 'history_control', 1, config)[0]
    second = PairedTraining(rows, 'candidate', 1, config)[0]
    assert first.shape == second.shape == (2, 4, 3, 128, 128)
    assert first.dtype == second.dtype == np.uint8
    assert all(r['role'] == 'train' for group in PairedTraining(rows, 'candidate', 1, config).groups for r in group)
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
    parser.add_argument('command', choices=('prepare', 'preflight', 'freeze', 'reuse-control', 'smoke', 'probe', 'finalize', 'train', 'evaluate'))
    parser.add_argument('--protocol', type=Path, default=HERE / 'protocol')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--normalization', choices=('batch', 'group1', 'group8'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pairs', type=int, default=256)
    args = parser.parse_args()
    if args.command == 'probe' and args.normalization is None:
        parser.error('probe requires --normalization')
    if args.command == 'prepare':
        prepare(args.protocol)
    elif args.command == 'preflight':
        preflight(args.protocol, args.pairs)
    elif args.command == 'freeze':
        freeze(args.protocol)
    elif args.command == 'reuse-control':
        reuse_control(args.protocol)
    elif args.command == 'probe':
        from source_probe import run_probe
        run_probe(args.protocol,args.normalization,args.workers)
    elif args.command == 'finalize':
        finalize(args.protocol,args.workers)
    elif args.command == 'smoke':
        smoke(args.protocol)
    elif args.command == 'train':
        assert args.arm is not None
        train(args.protocol, args.arm, args.workers)
    else:
        evaluate(args.protocol, args.workers)


if __name__ == '__main__':
    main()
