"""Train seed replicas and a residual-input CNN, then evaluate fixed score averages."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROUND16 = HERE.parent / 'transfer16_20261127'
ROUND17 = HERE.parent / 'transfer17_20261127'
ROUND22 = HERE.parent / 'transfer22_20261128'
PROTOCOL = HERE / 'protocol'
ARMS = {'seed101': (101, False), 'seed202': (202, False), 'residual42': (42, True)}
COMBINATIONS = {
    'seed101': {'seed101': 1.},
    'seed202': {'seed202': 1.},
    'residual42': {'residual42': 1.},
    'seed_average': {name: .25 for name in ('seed42', 'seed17', 'seed101', 'seed202')},
    'seed_residual_average': {
        'seed42': .125, 'seed17': .125, 'seed101': .125, 'seed202': .125, 'residual42': .5,
    },
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load_module('round22', ROUND22 / 'experiment.py')
original = load_module('round16', ROUND16 / 'experiment.py')
model_code = load_module('round16_model', ROUND16 / 'model.py')
from experiment import loader, predict, select_checkpoint_metrics


class Detector(model_code.PixelTexture):
    def __init__(self, residual_only=False):
        super().__init__(normalization='batch', objective='patch_evidence',
                         detail_family='chroma', backbone='delayed_stride')
        self.residual_only = residual_only
        self.codec_probe = False

    def patch_features(self, views):
        values = super().patch_features(views)
        if self.residual_only:
            # The first three channels are centered RGB. Keep the residual
            # channels and the separate color/grid evidence branches.
            values = torch.cat((torch.zeros_like(values[:, :3]), values[:, 3:]), dim=1)
        return values


def initial_hash(model):
    return sha256(b''.join(tensor.detach().cpu().numpy().tobytes()
                           for tensor in model.state_dict().values())).hexdigest()


def plan_inputs():
    r22, source, _ = core.load_config(ROUND22 / 'protocol')
    r16 = ROUND16 / 'protocol/protocol.json'
    r17 = ROUND17 / 'protocol/protocol.json'
    config = core.read_json(r16)
    paths = [Path(__file__), HERE / 'job.sbatch', r16, r17, ROUND16 / 'experiment.py',
             ROUND16 / 'model.py', ROUND22 / 'protocol/lock.json', core.DATA / 'train_val.csv']
    assert core.digest(ROUND16 / 'experiment.py') == config['code_sha256']['experiment.py']
    assert core.digest(ROUND16 / 'model.py') == config['code_sha256']['model.py']
    for name in ('grid_statistics.py', 'texture_statistics.py'):
        assert core.digest(core.SOURCE.parent / name) == config['code_sha256'][name]
    settings = {name: config[name] for name in ('seed', 'epochs', 'batch_images',
                'patches_per_image', 'updates_per_epoch', 'lr', 'min_lr', 'weight_decay',
                'stress_profiles', 'selection', 'calibration', 'amp', 'augmentation')}
    assert settings['amp'] is False
    assert config['data_sha256'] == source['data_sha256'] == core.read_json(r17)['data_sha256']
    rows = core.manifest(core.SOURCE)
    assert len({row['image_id'] for row in rows}) == 8000
    assert Counter((row['role'], row['label']) for row in rows) == {
        ('train', 0): 3200, ('train', 1): 3200, ('select', 0): 400, ('select', 1): 400,
        ('calibrate', 0): 200, ('calibrate', 1): 200, ('review', 0): 200, ('review', 1): 200,
    }
    original_split = {row['image_id']: (row['split'], int(row['label']))
                      for row in core.read_csv(core.DATA / 'train_val.csv')}
    assert set(original_split) == {row['image_id'] for row in rows}
    for row in rows:
        folder = '1_fake' if row['label'] == 1 else '0_real'
        assert '/' not in row['image_id']
        assert row['path'] == f"dataset-new/dataset/train/{folder}/{row['image_id']}"
        assert original_split[row['image_id']] == (
            'train' if row['role'] == 'train' else 'val', row['label'])

    locked = {}
    for name, protocol, arm in [('seed42', r16, 'delayed_stride'), ('seed17', r17, 'delayed_seed17')]:
        path = protocol.parent / arm / 'lock.json'
        entry = core.read_json(path)
        ckpt = protocol.parent / entry['checkpoint']
        assert entry['protocol_sha256'] == core.digest(protocol)
        assert entry['checkpoint_sha256'] == core.digest(ckpt)
        assert entry['backbone'] == 'delayed_stride' and entry['test_accessed'] is False
        paths.append(path)
        locked[name] = {'path': str(ckpt.relative_to(core.REPO)), 'epoch': entry['epoch'],
                        'sha256': entry['checkpoint_sha256'], 'init': entry['initial_weights_sha256'],
                        'protocol_sha256': entry['protocol_sha256']}
    assert locked['seed42']['sha256'] == r22['checkpoint_sha256']
    grid_lock = core.read_json(ROUND22 / 'protocol/lock.json')
    assert grid_lock['protocol_sha256'] == core.digest(ROUND22 / 'protocol/protocol.json')
    assert grid_lock['checkpoint_sha256'] == locked['seed42']['sha256']
    variants = {}
    for arm, (seed, residual) in ARMS.items():
        torch.manual_seed(seed)
        variants[arm] = {'seed': seed, 'residual_only': residual,
                         'initial_sha256': initial_hash(Detector(residual))}
    assert variants['residual42']['initial_sha256'] == locked['seed42']['init']
    assert len({variant['initial_sha256'] for variant in variants.values()}) == len(variants)
    return {'settings': settings, 'models': variants, 'locked_models': locked,
            'baseline_thresholds': grid_lock['locked_areas']['grid16']['thresholds'],
            'combinations': COMBINATIONS, 'grid_select': 3, 'grid_deployment': 4,
            'files': {str(path.relative_to(core.REPO)): core.digest(path) for path in paths},
            'manifest_sha256': config['data_sha256'], 'test_accessed': False}, rows


def train(plan, rows, arm, device, workers, smoke):
    model_spec = plan['models'][arm]
    config = dict(plan['settings'], seed=model_spec['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    model = Detector(model_spec['residual_only']).to(device)
    fingerprint = initial_hash(model)
    assert fingerprint == model_spec['initial_sha256']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    run = PROTOCOL / ('smoke' if smoke else 'full') / arm
    run.mkdir(parents=True, exist_ok=False)
    signature = core.digest(PROTOCOL / 'plan.json')
    selected = [r for r in rows if r['role'] == 'select']
    best, best_epoch, logs = (-1., -1.), None, []
    print(json.dumps({'stage': 'train_start', 'arm': arm, 'gpu': torch.cuda.get_device_name(),
                      'initial_sha256': fingerprint}), flush=True)
    for epoch in range(1, (1 if smoke else config['epochs']) + 1):
        started = time.monotonic()
        model.train()
        dataset = original.PairedTraining(rows, epoch, config)
        total_loss, correct, updates = 0., 0, 0
        for pairs in loader(dataset, workers=workers, batch=config['batch_images'] // 2):
            images = pairs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(pairs))
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach())
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            updates += 1
            if smoke and updates == 3:
                break
        assert updates == (3 if smoke else config['updates_per_epoch'])
        lr = schedule.get_last_lr()[0]
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'epoch': epoch, 'arm': arm,
                    'initial_sha256': fingerprint, 'plan_sha256': signature}, temp)
        temp.replace(checkpoint)
        if smoke:
            clone = Detector(model_spec['residual_only']).to(device)
            clone.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['weights'])
            if model_spec['residual_only']:
                values = model.patch_features(images[:1])
                assert not torch.count_nonzero(values[:, :3])
                assert torch.count_nonzero(values[:, 3:])
            for grid in (3, 4):
                for profile in core.PROFILES:
                    first = predict(model, selected[:4], profile, config, device, workers, grid_points=grid)
                    second = predict(clone, selected[:4], profile, config, device, workers, grid_points=grid)
                    np.testing.assert_array_equal(first, second)
            print(json.dumps({'stage': 'gpu_smoke_passed', 'arm': arm}), flush=True)
            return

        scores = {profile: predict(model, selected, profile, config, device, workers,
                                   grid_points=plan['grid_select']) for profile in core.PROFILES}
        aucs, key = select_checkpoint_metrics(selected, scores)
        if key > best:
            best, best_epoch = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'lr': lr, 'train_loss': total_loss / updates,
                 'train_accuracy': correct / (updates * config['batch_images']), 'selection_aurocs': aucs,
                 'best_epoch_so_far': best_epoch, 'seconds': time.monotonic() - started}
        logs.append(entry)
        core.write_json(run / 'epochs.json', logs)
        print(json.dumps(entry), flush=True)
    chosen = run / f'epoch-{best_epoch:02d}.pt'
    core.create_json(run / 'lock.json', {
        'arm': arm, 'epoch': best_epoch, 'sha256': core.digest(chosen),
        'plan_sha256': signature, 'initial_sha256': fingerprint, 'test_accessed': False,
    })


def ready_models(plan, device):
    models, records = {}, {}
    signature = core.digest(PROTOCOL / 'plan.json')
    for name, record in plan['locked_models'].items():
        model = Detector().to(device)
        state = torch.load(core.REPO / record['path'], map_location=device, weights_only=True)
        assert state['epoch'] == record['epoch'] and state['protocol_sha256'] == record['protocol_sha256']
        assert state['initial_weights_sha256'] == record['init']
        model.load_state_dict(state['weights'])
        models[name], records[name] = model, record
    for arm, spec in plan['models'].items():
        folder = PROTOCOL / 'full' / arm
        record = core.read_json(folder / 'lock.json')
        history = core.read_json(folder / 'epochs.json')
        assert len(history) == plan['settings']['epochs']
        assert all(item['updates'] == plan['settings']['updates_per_epoch'] for item in history)
        assert record['plan_sha256'] == signature and record['test_accessed'] is False
        assert record['initial_sha256'] == spec['initial_sha256'] and record['arm'] == arm
        path = folder / f"epoch-{record['epoch']:02d}.pt"
        assert core.digest(path) == record['sha256']
        state = torch.load(path, map_location=device, weights_only=True)
        for key in ('epoch', 'arm', 'plan_sha256', 'initial_sha256'):
            assert state[key] == record[key]
        model = Detector(spec['residual_only']).to(device)
        model.load_state_dict(state['weights'])
        models[arm], records[arm] = model, record
    return models, records


def score_all(models, rows, profile, plan, device, workers):
    member_scores = {name: predict(model, rows, profile, plan['settings'], device, workers,
                                   grid_points=plan['grid_deployment']) for name, model in models.items()}
    outputs = {name: sum(weight * member_scores[member] for member, weight in mixture.items())
               for name, mixture in plan['combinations'].items()}
    return {'seed42': member_scores['seed42'], **outputs}


def calibrate(plan, rows, models, records, device, workers):
    selected = [row for row in rows if row['role'] == 'calibrate']
    labels = np.array([row['label'] for row in selected])
    scores = {p: score_all(models, selected, p, plan, device, workers) for p in core.PROFILES}
    thresholds, objectives = {'seed42': plan['baseline_thresholds']}, {}
    for name in plan['combinations']:
        thresholds[name], objectives[name] = core.calibrate_profiles(
            labels, {p: values[name] for p, values in scores.items()})
    lock = {'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'checkpoints': records,
            'thresholds': thresholds, 'calibration_objectives': objectives, 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    review = [row for row in rows if row['role'] == 'review']
    labels = np.array([row['label'] for row in review])
    report = {}
    for profile in core.PROFILES:
        scores = score_all(models, review, profile, plan, device, workers)
        report[profile] = {name: core.measure(labels, values, thresholds[name])
                           for name, values in scores.items()}
    core.create_json(PROTOCOL / 'review.json', report)


def evaluate(plan, models, records, device, workers):
    path = PROTOCOL / 'lock.json'
    lock = core.read_json(path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert records == lock['checkpoints'] and (PROTOCOL / 'review.json').is_file()
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    reference = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(reference) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    annotations = core.read_csv(reference)
    ids = [r['image_id'] for r in annotations]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in uid for uid in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in annotations) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in annotations]
    labels = np.array([r['label'] for r in rows])
    scores = score_all(models, rows, 'native', plan, device, workers)
    reports = {name: core.measure(labels, values, lock['thresholds'][name])
               for name, values in scores.items()}
    correct = {name: (values >= lock['thresholds'][name]['primary']) == labels
               for name, values in scores.items()}
    indices = np.random.default_rng(20261128).integers(0, len(rows), (4000, len(rows)))
    for name, result in reports.items():
        result['correct'] = int(correct[name].sum())
        delta = correct[name].astype(float) - correct['seed42']
        result['paired_vs_seed42'] = {'gain': float(delta.mean()),
                                     'ci95': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'],
             **{name: float(values[i]) for name, values in scores.items()})
        for i, row in enumerate(rows)])
    core.create_json(PROTOCOL / 'test_results.json', {
        'reference_is_offline_not_official_ground_truth': True, 'n': len(rows), 'arms': reports,
    })
    print(json.dumps({name: result['primary'] for name, result in reports.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'train', 'calibrate', 'evaluate'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    plan, rows = plan_inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', plan)
        return
    assert plan == core.read_json(PROTOCOL / 'plan.json')
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == 'train':
        if args.arm is None:
            parser.error('train requires --arm')
        train(plan, rows, args.arm, device, args.workers, args.smoke)
    else:
        models, records = ready_models(plan, device)
        if args.stage == 'calibrate':
            calibrate(plan, rows, models, records, device, args.workers)
        else:
            evaluate(plan, models, records, device, args.workers)


if __name__ == '__main__':
    main()
