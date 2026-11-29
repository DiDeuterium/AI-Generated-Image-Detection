"""Fit a new regional score correction with the CNN frozen."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
import torch

HERE = Path(__file__).resolve().parent
REGIONAL = HERE.parent / 'transfer40_20261128'
spec = importlib.util.spec_from_file_location('round40', REGIONAL / 'experiment.py')
regional = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regional)
core = regional.core
PROTOCOL = HERE / 'protocol'
TRAIN_PROFILES = ('native', 'canvas_chain')


def inputs():
    plan, config, anchor = regional.inputs()
    frozen_path = REGIONAL / 'protocol/plan.json'
    lock_path = REGIONAL / 'protocol/lock.json'
    assert plan == core.read_json(frozen_path)
    lock = core.read_json(lock_path)
    assert lock['chosen'] == 'quadrant_mean' and lock['test_accessed'] is False
    assert lock['plan_sha256'] == core.digest(frozen_path)
    new = {'source_plan_sha256': core.digest(frozen_path), 'source_lock_sha256': core.digest(lock_path),
           'files': {n: core.digest(HERE / n) for n in ('experiment.py', 'job.sbatch')},
           'region_thresholds': lock['thresholds'], 'fit_profiles': list(TRAIN_PROFILES),
           'fit_images': 6400, 'ridge': .05, 'coef_bound': .5, 'test_accessed': False}
    return new, config, anchor


@torch.inference_mode()
def collect(model, device, rows, profile, config, workers):
    dataset = regional.Evaluation(rows, profile, config, grid_points=4)
    output = []
    model.eval()
    quadrants = torch.tensor(regional.QUADRANTS, device=device)
    interleaved = torch.tensor(regional.INTERLEAVED, device=device)

    def grouped(grid, which):
        return model(grid[:, which].flatten(0, 1)).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)

    for grid in regional.loader(dataset, workers=workers, batch=16):
        grid = grid.to(device, non_blocking=True)
        whole = model(grid).float().softmax(dim=1)[:, 1]
        quad = grouped(grid, quadrants)
        spread = grouped(grid, interleaved)
        baseline = .5 * (whole + quad.mean(dim=1))
        q = quad.sort(dim=1).values
        s = spread.sort(dim=1).values
        output.append(torch.stack((baseline, whole - quad.mean(dim=1),
                                   q[:, 1:3].mean(dim=1) - quad.mean(dim=1),
                                   s[:, 1:3].mean(dim=1) - quad.mean(dim=1),
                                   q[:, -1] - q[:, 0], s[:, -1] - s[:, 0]), dim=1).cpu().numpy())
    matrix = np.concatenate(output).astype(np.float64)
    assert matrix.shape == (len(rows), 6) and np.isfinite(matrix).all()
    return matrix


def design(values, shift, scale):
    return np.clip((values[:, 1:] - shift) / scale, -4, 4)


def offsets(values):
    return logit(np.clip(values[:, 0], 1e-6, 1 - 1e-6))


def fit(values, labels, plan):
    shift = values[:, 1:].mean(axis=0)
    scale = np.maximum(values[:, 1:].std(axis=0), .05)
    x = design(values, shift, scale)
    baseline = offsets(values)
    ridge = plan['ridge']
    bound = plan['coef_bound']

    def objective(theta):
        score = baseline + x @ theta[:-1] + theta[-1]
        err = expit(score) - labels
        loss = (np.logaddexp(0, score) - score * labels).mean() + .5 * ridge * np.square(theta[:-1]).sum()
        grad = np.r_[x.T @ err / len(err) + ridge * theta[:-1], err.mean()]
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method='L-BFGS-B',
                      bounds=[(-bound, bound)] * x.shape[1] + [(None, None)])
    assert result.success
    return {'shift': shift.tolist(), 'scale': scale.tolist(), 'parameters': result.x.tolist()}


def score(values, fit_result):
    delta = design(values, np.array(fit_result['shift']), np.array(fit_result['scale']))
    params = np.array(fit_result['parameters'])
    return expit(offsets(values) + delta @ params[:-1] + params[-1])


def development(model, device, config, plan, workers, smoke):
    manifest = core.manifest(core.SOURCE)
    roles = {role: [r for r in manifest if r['role'] == role]
             for role in ('train', 'calibrate', 'review')}
    assert {role: len(rows) for role, rows in roles.items()} == {'train': 6400, 'calibrate': 400, 'review': 400}
    assert all(row['path'].startswith('dataset-new/dataset/train/') for rows in roles.values() for row in rows)
    train = roles['train']
    if smoke:
        train = [r for label in (0, 1) for r in [x for x in train if x['label'] == label][:16]]
    labels = np.array([r['label'] for r in train])
    train_values = [collect(model, device, train, p, config, workers) for p in TRAIN_PROFILES]
    fitted = fit(np.concatenate(train_values), np.tile(labels, len(train_values)), plan)
    if smoke:
        for p, values in zip(TRAIN_PROFILES, train_values, strict=True):
            baseline = regional.score(model, device, train, p, config, workers, ('quadrant_mean',))
            np.testing.assert_array_equal(values[:, 0], baseline['quadrant_mean'])
            assert np.isfinite(score(values, fitted)).all()
        print('GPU smoke passed for frozen scores and new correction', flush=True)
        return
    cal = roles['calibrate']
    scores = {p: score(collect(model, device, cal, p, config, workers), fitted) for p in core.PROFILES}
    thresholds, objective = core.calibrate_profiles([r['label'] for r in cal], scores)
    lock = {'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'fitted': fitted,
            'thresholds': thresholds, 'calibration': objective, 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    review = roles['review']
    labels = np.array([r['label'] for r in review])
    comparisons = {}
    for profile in core.PROFILES:
        values = collect(model, device, review, profile, config, workers)
        comparisons[profile] = {'regional': core.measure(labels, values[:, 0], plan['region_thresholds']),
                                'candidate': core.measure(labels, score(values, fitted), thresholds)}
    core.create_json(PROTOCOL / 'review.json', comparisons)
    print(json.dumps(fitted), flush=True)


def evaluate(model, device, config, plan, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert (PROTOCOL / 'review.json').is_file()
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    reference = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(reference) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    rows = core.read_csv(reference)
    ids = [r['image_id'] for r in rows]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in image_id for image_id in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in rows) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in rows]
    labels = np.array([r['label'] for r in rows])
    values = collect(model, device, rows, 'native', config, workers)
    baseline, candidate = values[:, 0], score(values, lock['fitted'])
    first, second = plan['region_thresholds'], lock['thresholds']
    delta = ((candidate >= second['primary']) == labels).astype(float) - ((baseline >= first['primary']) == labels)
    samples = np.random.default_rng(20261128).integers(0, len(rows), (4000, len(rows)))
    report = {'reference_is_offline_not_official_ground_truth': True,
              'regional': core.measure(labels, baseline, first),
              'candidate': core.measure(labels, candidate, second),
              'paired': {'gain': float(delta.mean()),
                         'ci95': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=r['image_id'], label=r['label'], regional=float(a), candidate=float(b))
        for r, a, b in zip(rows, baseline, candidate, strict=True)])
    core.create_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps({n: report[n]['primary'] for n in ('regional', 'candidate')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze','smoke','development','evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    plan, config, anchor = inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', plan)
        return
    assert plan == core.read_json(PROTOCOL / 'plan.json')
    model, device = core.load_model(anchor)
    if args.stage == 'evaluate':
        evaluate(model, device, config, plan, args.workers)
    else:
        development(model, device, config, plan, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
