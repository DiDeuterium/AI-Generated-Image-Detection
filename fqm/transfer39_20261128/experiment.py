"""Compare fixed and scheduled exposure to unresized training images."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'transfer30_20261128'
PROTOCOL = HERE / 'protocol'
spec = importlib.util.spec_from_file_location('round30', PREVIOUS / 'experiment.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
core, original = shared.core, shared.original
predict, loader = shared.predict, shared.loader
ARMS = ('native50', 'native_curriculum')


def new_model(arm):
    assert arm in ARMS
    return shared.Detector()


class NativeExposure(original.PairedTraining):
    def __init__(self, rows, epoch, config, target):
        super().__init__(rows, epoch, config)
        self.native_override = (target - .2) / .8

    def __getitem__(self, index):
        seed = original.seed_int('train-processing-v1', self.config['seed'], self.epoch, index)
        params = original.parameters(seed)
        rng = np.random.default_rng(original.seed_int('native-exposure-v1', seed))
        if params['branch'] != 'light' and rng.random() < self.native_override:
            params['branch'] = 'light'
        crop_seed = original.seed_int('crop-v1', self.epoch, index)
        rendered = []
        for group, order in zip(self.groups, self.orders, strict=True):
            image = original.open_rgb(group[order[index]])
            changed = original.process(image, params)
            rendered.append(original.patches(changed, seed=crop_seed, count=self.config['patches_per_image']))
        return np.stack(rendered), params['branch'] == 'light'


def inputs():
    previous_path = PREVIOUS / 'protocol/plan.json'
    previous = core.read_json(previous_path)
    for name, expected in previous['files'].items():
        assert core.digest(core.REPO / name) == expected
    cfg = core.load_source_protocol(core.SOURCE)
    assert cfg['data_sha256'] == previous['manifest_sha256']
    rows = core.manifest(core.SOURCE)
    anchor = previous['locked_models']['seed42']
    assert core.digest(core.REPO / anchor['path']) == anchor['sha256']
    specs = {}
    for arm in ARMS:
        torch.manual_seed(previous['settings']['seed'])
        model = new_model(arm)
        specs[arm] = {'initial_sha256': shared.initial_hash(model)}
    assert all(item['initial_sha256'] == anchor['init'] for item in specs.values())
    plan = {'settings': previous['settings'], 'locked_models': {'seed42': anchor},
            'baseline_thresholds': previous['baseline_thresholds'], 'models': specs,
            'combinations': {arm: {arm: 1.} for arm in ARMS},
            'grid_select': previous['grid_select'], 'grid_deployment': previous['grid_deployment'],
            'native_start': .2, 'native_target': .5, 'scheduled_target_epoch': 13,
            'source_plan_sha256': core.digest(previous_path),
            'files': {name: core.digest(HERE / name) for name in ('experiment.py', 'job.sbatch')},
            'test_accessed': False}
    return plan, rows


def train(plan, rows, arm, device, workers, smoke):
    config = plan['settings']
    seed = config['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = new_model(arm).to(device)
    fingerprint = shared.initial_hash(model)
    assert fingerprint == plan['models'][arm]['initial_sha256']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'],
                                                          eta_min=config['min_lr'])
    run = PROTOCOL / ('smoke' if smoke else 'full') / arm
    run.mkdir(parents=True, exist_ok=False)
    signature = core.digest(PROTOCOL / 'plan.json')
    selected = [r for r in rows if r['role'] == 'select']
    best, best_epoch, logs = (-1., -1.), None, []
    for epoch in range(1, (1 if smoke else config['epochs']) + 1):
        started = time.monotonic()
        model.train()
        initial, final = plan['native_start'], plan['native_target']
        span = plan['scheduled_target_epoch'] - 1
        target = final if arm == 'native50' else initial + (final - initial) * min((epoch - 1) / span, 1.)
        dataset = NativeExposure(rows, epoch, config, target)
        total_loss, updates, native_pairs = 0., 0, 0
        if smoke:
            unchanged = original.PairedTraining(rows, epoch, config)
            matching = NativeExposure(rows, epoch, config, initial)
            for index in (0, 1, 42):
                np.testing.assert_array_equal(unchanged[index], matching[index][0])
        for pairs, light in loader(dataset, workers=workers, batch=config['batch_images'] // 2):
            images = pairs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(pairs))
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            native_pairs += int(light.sum())
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach())
            updates += 1
            if smoke and updates == 4:
                break
        assert updates == (4 if smoke else config['updates_per_epoch'])
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'epoch': epoch, 'arm': arm,
                    'initial_sha256': fingerprint, 'plan_sha256': signature}, temp)
        temp.replace(checkpoint)
        if smoke:
            clone = new_model(arm).to(device)
            clone.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['weights'])
            for grid in (3, 4):
                for profile in core.PROFILES:
                    first = predict(model, selected[:4], profile, config, device, workers, grid_points=grid)
                    second = predict(clone, selected[:4], profile, config, device, workers, grid_points=grid)
                    np.testing.assert_array_equal(first, second)
            print(json.dumps({'stage': 'gpu_smoke_passed', 'arm': arm}), flush=True)
            return
        scores = {profile: predict(model, selected, profile, config, device, workers,
                                   grid_points=plan['grid_select']) for profile in core.PROFILES}
        aucs, key = shared.select_checkpoint_metrics(selected, scores)
        if key > best:
            best, best_epoch = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'train_loss': total_loss / updates,
                 'native_target': target, 'native_pairs': native_pairs, 'native_fraction': native_pairs / len(dataset),
                 'selection_aurocs': aucs, 'best_epoch_so_far': best_epoch,
                 'seconds': time.monotonic() - started}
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
        model = shared.Detector().to(device)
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
        model = new_model(arm).to(device)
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
        result['epoch'] = records[name]['epoch']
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
    torch.set_num_threads(4)
    plan, rows = inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', plan)
        return
    assert plan == core.read_json(PROTOCOL / 'plan.json')
    assert torch.cuda.is_available()
    device = torch.device('cuda')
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
