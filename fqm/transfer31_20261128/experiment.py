"""Train image-level consistency across original and existing augmented views."""
import argparse
import importlib.util
import json
import math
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


class PairedViews(original.PairedTraining):
    def __getitem__(self, index):
        params = original.parameters(original.seed_int(
            'train-processing-v1', self.config['seed'], self.epoch, index))
        seed = original.seed_int('crop-v1', self.epoch, index)
        before, after = [], []
        for group, order in zip(self.groups, self.orders, strict=True):
            image = original.open_rgb(group[order[index]])
            changed = original.process(image, params)
            before.append(original.patches(image, seed=seed, count=self.config['patches_per_image']))
            after.append(original.patches(changed, seed=seed, count=self.config['patches_per_image']))
        return np.stack(before), np.stack(after)


def inputs():
    previous_path = PREVIOUS / 'protocol/plan.json'
    previous = core.read_json(previous_path)
    for name, expected in previous['files'].items():
        assert core.digest(core.REPO / name) == expected
    source = core.load_source_protocol(core.SOURCE)
    assert source['data_sha256'] == previous['manifest_sha256']
    return {'source_plan_sha256': core.digest(previous_path),
            'code_sha256': core.digest(Path(__file__)),
            'job_sha256': core.digest(HERE / 'job.sbatch'),
            'settings': previous['settings'], 'anchor': previous['locked_models']['seed42'],
            'anchor_thresholds': previous['baseline_thresholds'],
            'grid_select': previous['grid_select'], 'grid_deployment': previous['grid_deployment'],
            'consistency_weight': .25, 'test_accessed': False}


def consistency(logits_native, logits_changed):
    native = logits_native.log_softmax(dim=-1)
    changed = logits_changed.log_softmax(dim=-1)
    mean = torch.logaddexp(native, changed) - math.log(2.)
    return .5 * ((native.exp() * (native - mean)).sum(dim=-1).mean()
                 + (changed.exp() * (changed - mean)).sum(dim=-1).mean())


def score(model, rows, settings, device, workers, points):
    return {profile: shared.predict(model, rows, profile, settings, device, workers, grid_points=points)
            for profile in core.PROFILES}


def train(plan, device, workers, smoke):
    config = plan['settings']
    rows = core.manifest(core.SOURCE)
    selection = [row for row in rows if row['role'] == 'select']
    model = shared.Detector().to(device)
    assert shared.initial_hash(model) == plan['anchor']['init']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    run = PROTOCOL / ('smoke' if smoke else 'full')
    run.mkdir(exist_ok=False)
    signature = core.digest(PROTOCOL / 'plan.json')
    best, epoch_chosen, history = (-1., -1.), None, []
    if smoke:
        before_after = PairedViews(rows, 1, config)
        unchanged = original.PairedTraining(rows, 1, config)
        for index in (0, 42, 127):
            _, changed = before_after[index]
            np.testing.assert_array_equal(changed, unchanged[index])
    for epoch in range(1, (1 if smoke else config['epochs']) + 1):
        start = time.monotonic()
        model.train()
        loss_sum, js_sum, updates = 0., 0., 0
        dataset = PairedViews(rows, epoch, config)
        for native, changed in shared.loader(dataset, workers=workers, batch=config['batch_images'] // 2):
            images = torch.cat((native.flatten(0, 1), changed.flatten(0, 1))).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(native))
            optimizer.zero_grad(set_to_none=True)
            native_logits, changed_logits = model(images).chunk(2)
            js = consistency(native_logits, changed_logits)
            ce = .5 * (F.cross_entropy(native_logits, labels) + F.cross_entropy(changed_logits, labels))
            loss = ce + plan['consistency_weight'] * js
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())
            js_sum += float(js.detach())
            updates += 1
            if smoke and updates == 4:
                break
        assert updates == (4 if smoke else config['updates_per_epoch'])
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        path = run / f'epoch-{epoch:02d}.pt'
        tmp = path.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'epoch': epoch, 'plan_sha256': signature}, tmp)
        tmp.replace(path)
        if smoke:
            clone = shared.Detector().to(device)
            clone.load_state_dict(torch.load(path, map_location=device, weights_only=True)['weights'])
            assert js_sum > 0
            for points in (3, 4):
                one = score(model, selection[:8], config, device, workers, points)
                other = score(clone, selection[:8], config, device, workers, points)
                for profile in one:
                    np.testing.assert_array_equal(one[profile], other[profile])
            print(json.dumps({'stage': 'gpu_smoke_passed', 'updates': updates, 'seconds': time.monotonic() - start,
                              'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}), flush=True)
            return
        scores = score(model, selection, config, device, workers, plan['grid_select'])
        aucs, key = shared.select_checkpoint_metrics(selection, scores)
        if key > best:
            best, epoch_chosen = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'lr': lr, 'selection_aurocs': aucs,
                 'best_epoch_so_far': epoch_chosen, 'train_loss': loss_sum / updates,
                 'mean_js': js_sum / updates, 'seconds': time.monotonic() - start}
        history.append(entry)
        core.write_json(run / 'epochs.json', history)
        print(json.dumps(entry), flush=True)

    checkpoint = run / f'epoch-{epoch_chosen:02d}.pt'
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state['epoch'] == epoch_chosen and state['plan_sha256'] == signature
    model.load_state_dict(state['weights'])
    cal = [r for r in rows if r['role'] == 'calibrate']
    grid = plan['grid_deployment']
    cal_scores = score(model, cal, config, device, workers, grid)
    thresholds, objective = core.calibrate_profiles([r['label'] for r in cal], cal_scores)
    lock = {'epoch': epoch_chosen, 'checkpoint_sha256': core.digest(checkpoint),
            'plan_sha256': signature, 'thresholds': thresholds,
            'calibration_objective': objective, 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    review = [r for r in rows if r['role'] == 'review']
    reports = {p: core.measure([r['label'] for r in review], values, thresholds)
               for p, values in score(model, review, config, device, workers, grid).items()}
    core.create_json(PROTOCOL / 'review.json', reports)


def evaluate(plan, device, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json')
    assert lock['test_accessed'] is False and (PROTOCOL / 'review.json').is_file()
    checkpoint = PROTOCOL / 'full' / f"epoch-{lock['epoch']:02d}.pt"
    assert core.digest(checkpoint) == lock['checkpoint_sha256']
    model = shared.Detector().to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state['epoch'] == lock['epoch'] and state['plan_sha256'] == lock['plan_sha256']
    model.load_state_dict(state['weights'])
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    ref = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref)
    ids = [row['image_id'] for row in reference]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in item for item in ids)
    assert ids == [row['image_id'] for row in core.read_csv(template)]
    assert {label: sum(row['label'] == label for row in reference) for label in ('0', '1')} == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in reference]
    labels = np.array([r['label'] for r in rows])
    scores = shared.predict(model, rows, 'native', plan['settings'], device, workers,
                            grid_points=plan['grid_deployment'])
    prediction = scores >= lock['thresholds']['primary']
    anchor_path = core.REPO / plan['anchor']['path']
    assert core.digest(anchor_path) == plan['anchor']['sha256']
    anchor_model = shared.Detector().to(device)
    anchor_model.load_state_dict(torch.load(anchor_path, map_location=device, weights_only=True)['weights'])
    anchor_scores = shared.predict(anchor_model, rows, 'native', plan['settings'], device, workers,
                                   grid_points=plan['grid_deployment'])
    anchor_prediction = anchor_scores >= plan['anchor_thresholds']['primary']
    delta = (prediction == labels).astype(float) - (anchor_prediction == labels)
    indices = np.random.default_rng(20261128).integers(0, len(rows), (4000, len(rows)))
    result = {'reference_is_offline_not_official_ground_truth': True, 'epoch': lock['epoch'],
              'correct': int((prediction == labels).sum()),
              'metrics': core.measure(labels, scores, lock['thresholds']),
              'anchor': core.measure(labels, anchor_scores, plan['anchor_thresholds']),
              'paired_gain': {'estimate': float(delta.mean()),
                              'ci95': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], score=float(s), prediction=int(p))
        for row, s, p in zip(rows, scores, prediction, strict=True)])
    core.create_json(PROTOCOL / 'test_results.json', result)
    print(json.dumps(result['metrics']['primary']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    plan = inputs()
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
    seed = plan['settings']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if args.stage == 'evaluate':
        evaluate(plan, device, args.workers)
    else:
        train(plan, device, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
