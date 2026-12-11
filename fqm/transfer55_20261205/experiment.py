"""Compare complementary gap-fill models on development stress views."""
import argparse
from collections import Counter
import importlib.util
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit, logit
import torch

HERE = Path(__file__).resolve().parent
R49 = HERE.parent / 'transfer49_20261205'
R47 = HERE.parent / 'transfer47_20261204'
PROTOCOL = HERE / 'protocol'


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import sys
sys.path.insert(0, str(R49))
recent = load_script('wide49', R49 / 'experiment.py')
sys.path.pop(0)
gap = load_script('gap47', R47 / 'experiment.py')
core = gap.core
ANCHOR = 'wide_codec'
MEMBERS = (ANCHOR, 'fractional_periods', 'broad_geometry', 'new_seed404', 'gap_pure_202')
PROFILES = ('native', 'gap1', 'gap2', 'gap3', 'codec_bridge', 'shared_scale')
CAL_PROFILES = PROFILES[:-1]
SCORERS = ('grid16', 'quadrant_mean', 'flip_average')
MIXES = ('probability', 'log_odds')
WEIGHTS = (.25, .5, .75)
POOLS = ('all', 'different_texture', 'same_backbone')


def read(path):
    return json.loads(path.read_text())


def create(path, contents):
    with path.open('x') as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write('\n')


def inputs():
    core.load_protocol(gap.CORE_DIR / 'protocol')
    records, locks = {}, {}
    for name in MEMBERS:
        mod = gap if name == 'gap_pure_202' else recent
        path = mod.PROTOCOL / name / 'lock.json'
        lock = read(path)
        assert lock['test_accessed'] is False and lock['arm'] == name
        checkpoint = mod.PROTOCOL / lock['checkpoint']
        assert core.digest(checkpoint) == lock['checkpoint_sha256']
        locks[name] = lock
        records[name] = {'checkpoint': str(checkpoint.relative_to(gap.REPO)),
                         'sha256': core.digest(checkpoint), 'lock_sha256': core.digest(path),
                         'locked_scorer': lock['scorer'],
                         'thresholds': lock['thresholds'][lock['scorer']]['thresholds']}
    files = (Path(__file__), HERE / 'job.sbatch', R49 / 'experiment.py', R49 / 'periods.py',
             R47 / 'experiment.py', gap.CORE_DIR / 'protocol/manifest.csv')
    plan = {'models': records, 'profiles': list(PROFILES), 'calibration_profiles': list(CAL_PROFILES),
            'scorers': list(SCORERS), 'mixes': list(MIXES), 'wide_weights': list(WEIGHTS),
            'pools': list(POOLS), 'test_accessed': False,
            'files': {str(p.relative_to(gap.REPO)): core.digest(p) for p in files},
            'select_objective': 'mean operation-band recall among fixed development stress and ordinary views',
            'calibration_objective': 'maximize worst balanced accuracy over fixed calibration views'}
    return plan, locks


class Views(torch.utils.data.Dataset):
    def __init__(self, rows, profile):
        self.rows, self.profile = rows, profile

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = core.open_rgb(row)
        if self.profile == 'shared_scale':
            # A class-neutral interpolation between existing standard input scales.
            rng = np.random.default_rng(core.seed_int('shared-scale-v1', row['image_id']))
            image = recent.chain(image, int(rng.integers(360, 513)), 75)
        elif self.profile == 'codec_bridge':
            rng = np.random.default_rng(core.seed_int('codec-bridge-dev-v1', row['image_id']))
            quality = int(rng.choice((69, 73, 79, 83)))
            side = recent.group_side(row, quality, 0, index, 9)
            image = recent.chain(image, side, quality)
        elif self.profile != 'native':
            side = recent.group_side(row, 75, 0, index, recent.DRAWS[self.profile])
            image = recent.chain(image, side, 75)
        return core.patches(image, grid_points=4)


@torch.inference_mode()
def collect(models, rows, profile, device, workers, scores):
    store = {name: {scorer: [] for scorer in scores} for name in models}
    partition = torch.as_tensor(gap.QUADRANTS, device=device)
    for grid in core.loader(Views(rows, profile), workers=workers, batch=16):
        grid = grid.to(device, non_blocking=True)
        bags = grid[:, partition].flatten(0, 1) if 'quadrant_mean' in scores else None
        for name, model in models.items():
            baseline = model(grid).float().softmax(dim=1)[:, 1]
            for scorer in scores:
                if scorer == 'grid16':
                    value = baseline
                elif scorer == 'quadrant_mean':
                    local = model(bags).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)
                    value = .5 * (baseline + local.mean(dim=1))
                else:
                    views = [model(grid.flip(axis)).float().softmax(dim=1)[:, 1]
                             for axis in ((-1,), (-2,), (-1, -2))]
                    value = torch.stack([baseline, *views]).mean(dim=0)
                store[name][scorer].extend(value.cpu().tolist())
    return {name: {scorer: np.array(s) for scorer, s in values.items()} for name, values in store.items()}


def fuse(values, scorer, mix, wide_weight, pool):
    wide = values[ANCHOR][scorer]
    others = {
        'all': MEMBERS[1:],
        'different_texture': ('fractional_periods',),
        'same_backbone': ('broad_geometry', 'new_seed404', 'gap_pure_202'),
    }[pool]
    scores = np.stack([values[name][scorer] for name in others])
    if mix == 'log_odds':
        wide = logit(np.clip(wide, 1e-6, 1 - 1e-6))
        current = logit(np.clip(scores, 1e-6, 1 - 1e-6)).mean(axis=0)
        return expit(wide_weight * wide + (1 - wide_weight) * current)
    return wide_weight * wide + (1 - wide_weight) * scores.mean(axis=0)


def development(plan, models, device, workers, smoke):
    rows = core.manifest(gap.CORE_DIR / 'protocol')
    splits = {role: [row for row in rows if row['role'] == role] for role in ('select', 'calibrate', 'review')}
    assert {role: len(items) for role, items in splits.items()} == {'select': 800, 'calibrate': 400, 'review': 400}
    assert all(r['path'].startswith('dataset-new/dataset/train/') for v in splits.values() for r in v)
    select = splits['select']
    if smoke:
        result = collect(models, select[:16], 'shared_scale', device, workers, SCORERS)
        for mix in MIXES:
            assert np.isfinite(fuse(result, 'flip_average', mix, .5, 'all')).all()
        print('GPU smoke passed for all five members', flush=True)
        return
    labels = np.array([r['label'] for r in select])
    measured = {}
    for profile in PROFILES:
        measured[profile] = collect(models, select, profile, device, workers, SCORERS)
        print('select', profile, flush=True)
    options = []
    for scorer, mix, weight, pool in product(SCORERS, MIXES, WEIGHTS, POOLS):
        bands = {p: core.roc_operating_band(labels, fuse(v, scorer, mix, weight, pool)) for p, v in measured.items()}
        options.append({'scorer': scorer, 'mix': mix, 'wide_weight': weight, 'pool': pool, 'by_profile': bands,
                        'mean': float(np.mean(list(bands.values())))})
    options.sort(key=lambda x: (x['mean'], min(x['by_profile'].values()), x['by_profile']['native']),
                 reverse=True)
    chosen = options[0]
    create(PROTOCOL / 'selection.json', {'chosen': chosen, 'options': options})
    scorer, mix, weight, pool = (chosen[key] for key in ('scorer', 'mix', 'wide_weight', 'pool'))
    profiles = CAL_PROFILES
    calibration = splits['calibrate']
    labels = np.array([r['label'] for r in calibration])
    scores = {p: fuse(collect(models, calibration, p, device, workers, (scorer,)), scorer, mix, weight, pool)
              for p in profiles}
    thresholds, objective = core.calibrate_profiles(labels, scores)
    lock = {'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'chosen': chosen,
            'thresholds': thresholds, 'calibration_objective': objective, 'test_accessed': False}
    create(PROTOCOL / 'lock.json', lock)
    print('Locked', json.dumps(lock), flush=True)
    review = splits['review']
    rlabels = np.array([r['label'] for r in review])
    report = {p: core.metrics(rlabels, fuse(collect(models, review, p, device, workers, (scorer,)),
                                           scorer, mix, weight, pool), thresholds['primary'])
              for p in PROFILES}
    create(PROTOCOL / 'review.json', report)


def evaluate(plan, models, device, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = read(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert (PROTOCOL / 'review.json').is_file()
    create(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = read(gap.CORE_DIR / 'protocol/data_checks.json')['reference_check']
    ref = gap.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    annotations = core.read_csv(ref)
    ids = [r['image_id'] for r in annotations]
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in item for item in ids)
    assert Counter(r['label'] for r in annotations) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in annotations]
    scorer, mix, weight, pool = (lock['chosen'][k] for k in ('scorer', 'mix', 'wide_weight', 'pool'))
    values = collect(models, rows, 'native', device, workers, tuple(dict.fromkeys((scorer, plan['models'][ANCHOR]['locked_scorer']))))
    whole = fuse(values, scorer, mix, weight, pool)
    labels = np.array([r['label'] for r in rows])
    baseline = values[ANCHOR][plan['models'][ANCHOR]['locked_scorer']]
    baseline_cutoff = plan['models'][ANCHOR]['thresholds']['primary']
    threshold = lock['thresholds']['primary']
    delta = ((whole >= threshold) == labels).astype(float) - ((baseline >= baseline_cutoff) == labels)
    idx = np.random.default_rng(20261205).integers(0, len(rows), (4000, len(rows)))
    result = {'reference_is_offline_not_official_ground_truth': True,
              'candidate': core.metrics(labels, whole, threshold),
              'wide_codec': core.metrics(labels, baseline, baseline_cutoff), 'chosen': lock['chosen'],
              'paired_gain': {'estimate': float(delta.mean()),
                              'ci95': np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()}}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=r['image_id'], label=r['label'], candidate=float(v), wide_codec=float(b))
        for r, v, b in zip(rows, whole, baseline, strict=True)])
    create(PROTOCOL / 'test_results.json', result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'development', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    plan, locks = inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        create(PROTOCOL / 'plan.json', plan)
        return
    assert plan == read(PROTOCOL / 'plan.json') and torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    models = {}
    for name in MEMBERS:
        module = gap if name == 'gap_pure_202' else recent
        models[name] = module.load_locked_model(locks[name], name, device)
    if args.stage == 'evaluate':
        evaluate(plan, models, device, args.workers)
    else:
        development(plan, models, device, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
