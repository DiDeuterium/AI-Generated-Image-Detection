"""Fit real-only feature densities and validate a complementary score."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
import torch

HERE = Path(__file__).resolve().parent
ROUND22 = HERE.parent / 'transfer22_20261128'
spec = importlib.util.spec_from_file_location('round22', ROUND22 / 'experiment.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from experiment import Evaluation, loader

PROTOCOL = HERE / 'protocol'
TRAIN_PROFILES = ('native', 'canvas_chain')
SHRINKAGE = .25
MIN_GROUP = 128


def inputs():
    frozen, config, anchor = core.load_config(ROUND22 / 'protocol')
    lock_path = ROUND22 / 'protocol/lock.json'
    grid_lock = core.read_json(lock_path)
    assert grid_lock['checkpoint_sha256'] == frozen['checkpoint_sha256'] == anchor['checkpoint_sha256']
    assert grid_lock['protocol_sha256'] == core.digest(ROUND22 / 'protocol/protocol.json')
    arm = grid_lock['locked_areas']['grid16']
    assert arm['grid_points'] == 4
    plan = {'anchor_sha256': anchor['checkpoint_sha256'], 'lock_sha256': core.digest(lock_path),
            'manifest_sha256': config['data_sha256'], 'grid_points': 4,
            'thresholds': arm['thresholds'], 'train_density_profiles': list(TRAIN_PROFILES),
            'shrinkage': SHRINKAGE, 'min_source_count': MIN_GROUP, 'ridge': .01,
            'fit_role': 'train', 'training_crossfit_folds': 4,
            'files': {name: core.digest(HERE / name) for name in ('experiment.py', 'job.sbatch')},
            'test_accessed': False}
    return plan, config, anchor


@torch.inference_mode()
def features(model, device, rows, profile, config, workers, grid):
    model.eval()
    pooled, margins, probabilities = [], [], []

    def capture(module, args):
        pooled.append(args[0].float().cpu().numpy())

    hook = model.classifier.register_forward_pre_hook(capture)
    try:
        dataset = Evaluation(rows, profile, config, grid_points=grid)
        for images in loader(dataset, workers=workers, batch=16):
            logits = model(images.to(device, non_blocking=True)).float()
            margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            probabilities.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    finally:
        hook.remove()
    result = tuple(np.concatenate(values).astype(float) for values in (pooled, margins, probabilities))
    assert all(len(values) == len(rows) and np.isfinite(values).all() for values in result)
    return result


def mahalanobis(x, centers, factors, medians, spreads):
    distances = []
    for center, factor, median, spread in zip(centers, factors, medians, spreads, strict=True):
        whitened = solve_triangular(factor, (x - center).T, lower=True, check_finite=False)
        distance = np.sqrt((whitened ** 2).mean(axis=0))
        distances.append((distance - median) / spread)
    return np.min(distances, axis=0)


def fit_density(views, sources):
    joined = np.concatenate(list(views.values()))
    scale = np.maximum(joined.std(axis=0), 1e-4)
    groups = [name for name, count in sorted(Counter(sources).items()) if count >= MIN_GROUP]
    centers, factors, medians, spreads = [], [], [], []
    for data in views.values():
        data = data / scale
        for subset in (data, *(data[sources == group] for group in groups)):
            center = subset.mean(axis=0)
            cov = np.cov(subset, rowvar=False)
            cov = (1 - SHRINKAGE) * cov + SHRINKAGE * np.diag(np.maximum(cov.diagonal(), 1e-4))
            factor = np.linalg.cholesky(cov)
            distance = mahalanobis(subset, [center], [factor], [0.], [1.])
            median = float(np.median(distance))
            spread = max(float(np.median(np.abs(distance - median)) * 1.4826), .025)
            centers.append(center)
            factors.append(factor)
            medians.append(median)
            spreads.append(spread)
    return {k: np.asarray(v) for k, v in {
        'scale': scale, 'centers': centers, 'factors': factors, 'medians': medians, 'spreads': spreads,
    }.items()}


def matrix(feature_tuple, density):
    embeddings, logits, _ = feature_tuple
    score = mahalanobis(embeddings / density['scale'], density['centers'], density['factors'],
                        density['medians'], density['spreads'])
    return np.column_stack((logits, np.clip(score, -8., 12.)))


def fit_combination(features, labels, ridge):
    shift, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    design = (features - shift) / scale

    def objective(theta):
        logits = design @ theta[:2] + theta[2]
        prob = expit(logits)
        loss = (np.logaddexp(0, logits) - logits * labels).mean() + .5 * ridge * theta[:2] @ theta[:2]
        error = prob - labels
        gradient = np.r_[design.T @ error / len(error) + ridge * theta[:2], error.mean()]
        return loss, gradient

    opt = minimize(objective, (1., .1, 0.), jac=True, method='L-BFGS-B',
                   bounds=((1e-6, None), (0., None), (None, None)))
    assert opt.success
    return shift, scale, opt.x


def predict_combined(values, density, shift, scale, theta):
    design = (matrix(values, density) - shift) / scale
    return expit(design @ theta[:2] + theta[2])


def fit(plan, config, model, device, workers, smoke):
    rows = core.manifest(core.SOURCE)
    groups = {role: [r for r in rows if r['role'] == role]
              for role in ('train', 'select', 'calibrate', 'review')}
    assert {k: len(v) for k, v in groups.items()} == {
        'train': 6400, 'select': 800, 'calibrate': 400, 'review': 400}
    assert all(r['path'].startswith('dataset-new/dataset/train/') for r in rows)
    training = groups['train']
    assert Counter(r['label'] for r in training) == {0: 3200, 1: 3200}
    if smoke:
        training = [r for label in (0, 1)
                    for r in [item for item in training if item['label'] == label][:32]]
    grid = plan['grid_points']
    bank = {p: features(model, device, training, p, config, workers, grid) for p in TRAIN_PROFILES}
    labels = np.array([r['label'] for r in training])
    sources = np.array([r['source'] for r in training])
    rng = np.random.default_rng(42)
    folds = np.empty(len(training), dtype=int)
    fold_count = plan['training_crossfit_folds']
    for source in sorted(set(sources)):
        indices = rng.permutation(np.flatnonzero(sources == source))
        folds[indices] = np.arange(len(indices)) % fold_count
    assert set(folds) == set(range(fold_count))
    matrices = {p: np.empty((len(training), 2)) for p in TRAIN_PROFILES}
    for fold in range(fold_count):
        inside = (folds != fold) & (labels == 0)
        outside = folds == fold
        local_density = fit_density({p: values[0][inside] for p, values in bank.items()}, sources[inside])
        for profile, values in bank.items():
            matrices[profile][outside] = matrix(tuple(v[outside] for v in values), local_density)
    shift, scale, theta = fit_combination(np.concatenate(list(matrices.values())),
                                          np.tile(labels, len(matrices)), plan['ridge'])
    real = labels == 0
    density = fit_density({p: values[0][real] for p, values in bank.items()}, sources[real])
    if smoke:
        assert all(np.isfinite(value).all() for value in (shift, scale, theta))
        print('GPU smoke passed for feature bank and training-only cross-fit', flush=True)
        return

    print('Fitted standardized coefficients', theta.tolist(), flush=True)
    arrays_path = PROTOCOL / 'density.npz'
    np.savez_compressed(arrays_path, **density, shift=shift, design_scale=scale, theta=theta)
    calibration = groups['calibrate']
    probabilities = {
        p: predict_combined(features(model, device, calibration, p, config, workers, grid),
                            density, shift, scale, theta)
        for p in core.PROFILES
    }
    thresholds, objective = core.calibrate_profiles([r['label'] for r in calibration], probabilities)
    lock = {'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'density_sha256': core.digest(arrays_path),
            'thresholds': thresholds, 'calibration_objective': objective,
            'standardized_coefficients': theta.tolist(), 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)

    review = groups['review']
    labels = np.array([r['label'] for r in review])
    report = {}
    for p in core.PROFILES:
        values = features(model, device, review, p, config, workers, grid)
        enhanced = predict_combined(values, density, shift, scale, theta)
        report[p] = {'anchor': core.measure(labels, values[2], plan['thresholds']),
                     'enhanced': core.measure(labels, enhanced, thresholds)}
    core.create_json(PROTOCOL / 'review.json', report)
    print('Fit, calibration and review complete', flush=True)


def evaluate(plan, config, model, device, workers):
    path = PROTOCOL / 'lock.json'
    lock = core.read_json(path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert (PROTOCOL / 'review.json').is_file()
    arrays_path = PROTOCOL / 'density.npz'
    assert lock['density_sha256'] == core.digest(arrays_path)
    with np.load(arrays_path, allow_pickle=False) as arrays:
        density = {name: arrays[name] for name in ('scale', 'centers', 'factors', 'medians', 'spreads')}
        shift, scale, theta = (arrays[name] for name in ('shift', 'design_scale', 'theta'))
    assert theta.tolist() == lock['standardized_coefficients']
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    ref_path = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref_path) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref_path)
    ids = [r['image_id'] for r in reference]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in i for i in ids)
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in reference) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in reference]
    labels = np.array([r['label'] for r in rows])
    values = features(model, device, rows, 'native', config, workers, plan['grid_points'])
    enhanced = predict_combined(values, density, shift, scale, theta)
    base = values[2]
    delta = ((enhanced >= lock['thresholds']['primary']) == labels).astype(float) - (
        (base >= plan['thresholds']['primary']) == labels)
    indices = np.random.default_rng(20261128).integers(0, len(rows), (4000, len(rows)))
    report = {'reference_is_offline_not_official_ground_truth': True,
              'anchor': core.measure(labels, base, plan['thresholds']),
              'enhanced': core.measure(labels, enhanced, lock['thresholds']),
              'paired_gain': {'estimate': float(delta.mean()),
                              'ci95': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], anchor=float(a), enhanced=float(b))
        for row, a, b in zip(rows, base, enhanced, strict=True)])
    core.create_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps({name: report[name]['primary'] for name in ('anchor', 'enhanced')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'fit', 'evaluate'))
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
        evaluate(plan, config, model, device, args.workers)
    else:
        fit(plan, config, model, device, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
