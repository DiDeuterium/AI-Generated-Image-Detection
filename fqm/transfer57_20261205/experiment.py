"""Use one fixed complement blend, preserving each member's own scorer."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R55 = HERE.parent / 'transfer55_20261205'
spec = importlib.util.spec_from_file_location('fusion55', R55 / 'experiment.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
core = shared.core
P = HERE / 'protocol'
MEMBERS = ('wide_codec', 'fractional_periods')
PROFILES = ('native', 'gap1', 'gap2', 'gap3', 'codec_bridge')


def inputs():
    plan, locks = shared.inputs()
    selected = {name: plan['models'][name] for name in MEMBERS}
    config = {'models': selected, 'weights': dict.fromkeys(MEMBERS, .5),
              'profiles': list(PROFILES), 'test_accessed': False,
              'code_sha256': core.digest(Path(__file__)),
              'upstream_plan_sha256': core.digest(R55 / 'protocol/plan.json')}
    return config, {name: locks[name] for name in MEMBERS}


@torch.inference_mode()
def scores(models, locks, rows, profile, device, workers):
    store = {name: [] for name in MEMBERS}
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    for grid in core.loader(shared.Views(rows, profile), workers=workers, batch=8):
        grid = grid.to(device)
        for name, model in models.items():
            output = model(grid).float().softmax(dim=1)[:, 1]
            scorer = locks[name]['scorer']
            if scorer == 'quadrant_mean':
                groups = grid[:, quadrants].flatten(0, 1)
                region = model(groups).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)
                output = .5 * (output + region.mean(dim=1))
            else:
                assert scorer == 'grid16'
            store[name].extend(output.cpu().tolist())
    parts = {name: np.array(part) for name, part in store.items()}
    both = np.stack(list(parts.values()))
    assert np.isfinite(both).all() and both.shape == (2, len(rows))
    return parts[MEMBERS[0]], both.mean(axis=0)


def development(plan, models, locks, device, workers, smoke):
    rows = core.manifest(shared.gap.CORE_DIR / 'protocol')
    calibration = [r for r in rows if r['role'] == 'calibrate']
    review = [r for r in rows if r['role'] == 'review']
    assert len(calibration) == len(review) == 400
    assert all(r['path'].startswith('dataset-new/dataset/train/') for r in [*calibration, *review])
    if smoke:
        _, both = scores(models, locks, calibration[:8], 'codec_bridge', device, workers)
        assert len(both) == 8
        print('CPU smoke passed for separate locked scorers', flush=True)
        return
    cal = {p: scores(models, locks, calibration, p, device, workers)[1] for p in PROFILES}
    thresholds, objective = core.calibrate_profiles([r['label'] for r in calibration], cal)
    lock = {'plan_sha256': core.digest(P / 'plan.json'), 'thresholds': thresholds,
            'calibration_objective': objective, 'test_accessed': False}
    shared.create(P / 'lock.json', lock)
    labels = np.array([r['label'] for r in review])
    report = {}
    for profile in PROFILES:
        base, both = scores(models, locks, review, profile, device, workers)
        report[profile] = {'anchor': core.metrics(labels, base, plan['models'][MEMBERS[0]]['thresholds']['primary']),
                           'candidate': core.metrics(labels, both, thresholds['primary'])}
    shared.create(P / 'review.json', report)
    print(json.dumps(lock), flush=True)


def evaluate(plan, models, locks, device, workers):
    lock = shared.read(P / 'lock.json')
    assert lock['test_accessed'] is False and lock['plan_sha256'] == core.digest(P / 'plan.json')
    assert (P / 'review.json').is_file()
    shared.create(P / 'test_evaluation_started.json', {'lock_sha256': core.digest(P / 'lock.json')})
    refs = shared.read(shared.gap.CORE_DIR / 'protocol/data_checks.json')['reference_check']
    path = shared.gap.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(path) == refs['reference_sha256'] and core.digest(template) == refs['template_sha256']
    table = core.read_csv(path)
    ids = [r['image_id'] for r in table]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in i for i in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in table) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in table]
    labels = np.array([r['label'] for r in rows])
    base, both = scores(models, locks, rows, 'native', device, workers)
    candidate_cutoff = lock['thresholds']['primary']
    anchor_cutoff = plan['models'][MEMBERS[0]]['thresholds']['primary']
    delta = ((both >= candidate_cutoff) == labels).astype(float) - ((base >= anchor_cutoff) == labels)
    samples = np.random.default_rng(20261205).integers(0, len(rows), (4000, len(rows)))
    report = {'reference_is_offline_not_official_ground_truth': True,
              'anchor': core.metrics(labels, base, anchor_cutoff),
              'candidate': core.metrics(labels, both, candidate_cutoff),
              'paired_gain': {'estimate': float(delta.mean()),
                              'ci95': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(P / 'test_scores.csv', [dict(image_id=r['image_id'], label=r['label'], anchor=float(a),
                                               candidate=float(b))
                                           for r, a, b in zip(rows, base, both, strict=True)])
    shared.create(P / 'test_results.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'development', 'evaluate'))
    args = parser.parse_args()
    plan, locks = inputs()
    if args.stage == 'freeze':
        P.mkdir(exist_ok=True)
        shared.create(P / 'plan.json', plan)
        return
    assert plan == shared.read(P / 'plan.json')
    torch.set_num_threads(12)
    device = torch.device('cpu')
    models = {name: shared.recent.load_locked_model(lock, name, device) for name, lock in locks.items()}
    if args.stage == 'evaluate':
        evaluate(plan, models, locks, device, 6)
    else:
        development(plan, models, locks, device, 6, args.stage == 'smoke')


if __name__ == '__main__':
    main()
