"""Lock robust regional bag scoring on development data."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROUND22 = HERE.parent / 'transfer22_20261128'
spec = importlib.util.spec_from_file_location('round22', ROUND22 / 'experiment.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from experiment import Evaluation, loader, predict

PROTOCOL = HERE / 'protocol'
ARMS = ('quadrant_mean', 'quadrant_median', 'interleaved_median')
QUADRANTS = ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
INTERLEAVED = ((0, 2, 8, 10), (1, 3, 9, 11), (4, 6, 12, 14), (5, 7, 13, 15))


def inputs():
    frozen, config, checkpoint = core.load_config(ROUND22 / 'protocol')
    path = ROUND22 / 'protocol/lock.json'
    grid_lock = core.read_json(path)
    assert grid_lock['protocol_sha256'] == core.digest(ROUND22 / 'protocol/protocol.json')
    assert grid_lock['checkpoint_sha256'] == frozen['checkpoint_sha256'] == checkpoint['checkpoint_sha256']
    arm = grid_lock['locked_areas']['grid16']
    assert arm['grid_points'] == 4
    plan = {'anchor_sha256': frozen['checkpoint_sha256'], 'grid_lock_sha256': core.digest(path),
            'anchor_thresholds': arm['thresholds'], 'profiles': list(core.PROFILES),
            'arms': list(ARMS), 'grid': 4, 'global_weight': .5,
            'groups': {'quadrants': [list(g) for g in QUADRANTS],
                       'interleaved': [list(g) for g in INTERLEAVED]},
            'selection': 'mean fake recall at true recall 75–85% over five profiles; ties by native then order in plan',
            'files': {name: core.digest(HERE / name) for name in ('experiment.py', 'job.sbatch')},
            'test_accessed': False}
    return plan, config, checkpoint


@torch.inference_mode()
def score(model, device, rows, profile, config, workers, candidates):
    model.eval()
    parts = {name: [] for name in ('anchor', *candidates)}
    dataset = Evaluation(rows, profile, config, grid_points=4)
    quadrants = torch.tensor(QUADRANTS, device=device)
    interleaved = torch.tensor(INTERLEAVED, device=device)

    def grouped(input_views, partition):
        bags = input_views[:, partition].flatten(0, 1)
        return model(bags).float().softmax(dim=1)[:, 1].reshape(len(input_views), 4)

    for grid in loader(dataset, workers=workers, batch=16):
        grid = grid.to(device, non_blocking=True)
        baseline = model(grid).float().softmax(dim=1)[:, 1]
        parts['anchor'].extend(baseline.cpu().tolist())
        if {'quadrant_mean', 'quadrant_median'}.intersection(candidates):
            local = grouped(grid, quadrants)
            if 'quadrant_mean' in candidates:
                parts['quadrant_mean'].extend((.5 * (baseline + local.mean(dim=1))).cpu().tolist())
            if 'quadrant_median' in candidates:
                median = local.sort(dim=1).values[:, 1:3].mean(dim=1)
                parts['quadrant_median'].extend((.5 * (baseline + median)).cpu().tolist())
        if 'interleaved_median' in candidates:
            local = grouped(grid, interleaved)
            median = local.sort(dim=1).values[:, 1:3].mean(dim=1)
            parts['interleaved_median'].extend((.5 * (baseline + median)).cpu().tolist())
    result = {name: np.asarray(part) for name, part in parts.items()}
    assert all(len(part) == len(rows) and np.isfinite(part).all() for part in result.values())
    return result


def labels_for(rows):
    return np.array([row['label'] for row in rows])


def development(model, device, plan, config, workers, smoke):
    manifest = core.manifest(core.SOURCE)
    splits = {role: [r for r in manifest if r['role'] == role] for role in ('select','calibrate','review')}
    for rows in splits.values():
        assert all(r['path'].startswith('dataset-new/dataset/train/') for r in rows)
    assert {role: len(rows) for role, rows in splits.items()} == {'select': 800, 'calibrate': 400, 'review': 400}
    rows = splits['select']
    if smoke:
        rows = rows[:16]
        for profile in core.PROFILES:
            result = score(model, device, rows, profile, config, workers, ARMS)
            expected = predict(model, rows, profile, config, device, workers, grid_points=4)
            np.testing.assert_array_equal(result['anchor'], expected)
        print('GPU smoke passed for regional bag scoring', flush=True)
        return

    labels = labels_for(rows)
    scores = {p: score(model, device, rows, p, config, workers, ARMS) for p in core.PROFILES}
    bands = {name: {p: core.roc_operating_band(labels, values[name]) for p, values in scores.items()}
             for name in ('anchor', *ARMS)}
    chosen = max(ARMS, key=lambda n: (np.mean(list(bands[n].values())), bands[n]['native'], -ARMS.index(n)))
    core.create_json(PROTOCOL / 'selection.json', {'operating_bands': bands, 'chosen': chosen})
    print('Selected', chosen, flush=True)
    cal = splits['calibrate']
    scores = {p: score(model, device, cal, p, config, workers, (chosen,))[chosen] for p in core.PROFILES}
    thresholds, objective = core.calibrate_profiles(labels_for(cal), scores)
    lock = {'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'chosen': chosen, 'thresholds': thresholds,
            'calibration_objective': objective, 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    rows = splits['review']
    labels = labels_for(rows)
    report = {}
    for p in core.PROFILES:
        scores = score(model, device, rows, p, config, workers, (chosen,))
        report[p] = {'anchor': core.measure(labels, scores['anchor'], plan['anchor_thresholds']),
                     'candidate': core.measure(labels, scores[chosen], thresholds)}
    core.create_json(PROTOCOL / 'review.json', report)
    print('Calibration and review complete', flush=True)


def evaluate(model, device, plan, config, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert lock['chosen'] in ARMS and (PROTOCOL / 'review.json').is_file()
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    reference = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(reference) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    annotations = core.read_csv(reference)
    ids = [r['image_id'] for r in annotations]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in name for name in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in annotations) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in annotations]
    labels = labels_for(rows)
    chosen = lock['chosen']
    by_arm = score(model, device, rows, 'native', config, workers, (chosen,))
    anchor, candidate = by_arm['anchor'], by_arm[chosen]
    correct_base = (anchor >= plan['anchor_thresholds']['primary']) == labels
    correct_new = (candidate >= lock['thresholds']['primary']) == labels
    delta = correct_new.astype(float) - correct_base
    samples = np.random.default_rng(20261128).integers(0, len(rows), (4000, len(rows)))
    report = {'reference_is_offline_not_official_ground_truth': True, 'chosen': chosen,
              'anchor': core.measure(labels, anchor, plan['anchor_thresholds']),
              'candidate': core.measure(labels, candidate, lock['thresholds']),
              'paired_difference': {'estimate': float(delta.mean()), 'rescued': int((delta > 0).sum()),
                                    'lost': int((delta < 0).sum()),
                                    'ci95': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], anchor=float(a), candidate=float(b))
        for row, a, b in zip(rows, anchor, candidate, strict=True)])
    core.create_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps({'chosen': chosen, 'primary': report['candidate']['primary']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze','smoke','development','evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    plan, config, checkpoint = inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', plan)
        return
    assert plan == core.read_json(PROTOCOL / 'plan.json')
    model, device = core.load_model(checkpoint)
    if args.stage == 'evaluate':
        evaluate(model, device, plan, config, args.workers)
    else:
        development(model, device, plan, config, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
