"""Select a small fixed ensemble on development data, then score it once."""
import argparse
from collections import Counter
import importlib.util
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'round22', HERE.parent / 'transfer22_20261128' / 'experiment.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from experiment import Evaluation, loader, predict, breakdown

PROTOCOL = HERE / 'protocol'
ANCHOR = 'delayed42'
ROUNDS = {
    'delayed42': ('transfer16_20261127', 'delayed_stride'),
    'mid_readout': ('transfer16_20261127', 'mid_readout'),
    'delayed17': ('transfer17_20261127', 'delayed_seed17'),
    'baseline17': ('transfer17_20261127', 'baseline_seed17'),
    'delayed_two': ('transfer17_20261127', 'delayed_two_seed42'),
    'wide_deep': ('transfer18_20261128', 'wide_deep'),
    'phase_projection': ('transfer19_20261128', 'phase_projection'),
    'eight_patches': ('transfer23_20261128', 'eight_train_patches'),
    'condition_rank': ('transfer24_20261128', 'condition_rank'),
    'band_rank': ('transfer24_20261128', 'band_rank'),
    'canonical_crop': ('transfer26_20261128', 'full/canonical_crop'),
}
ANCHOR_WEIGHTS = (.4, .5, .625, .75)
REPO = core.REPO


def lock_inputs():
    source_config = core.load_source_protocol(core.SOURCE)
    round22 = HERE.parent / 'transfer22_20261128' / 'protocol'
    _, _, source_lock = core.load_config(round22)
    grid_lock = core.read_json(round22 / 'lock.json')
    assert grid_lock['checkpoint_sha256'] == source_lock['checkpoint_sha256']
    assert grid_lock['protocol_sha256'] == core.digest(round22 / 'protocol.json')
    assert grid_lock['locked_areas']['grid16']['grid_points'] == 4
    records = {}
    for name, (round_dir, arm) in ROUNDS.items():
        directory = HERE.parent / round_dir
        member_protocol = directory / 'protocol'
        lock_path = member_protocol / arm / 'lock.json'
        lock = core.read_json(lock_path)
        train_protocol = member_protocol / 'protocol.json'
        assert core.digest(train_protocol) == lock['protocol_sha256']
        assert lock['test_accessed'] is False
        if name == 'canonical_crop':
            cfg = core.read_json(train_protocol)
            assert cfg['fingerprints'][str((core.SOURCE / 'protocol.json').relative_to(REPO))] == core.digest(
                core.SOURCE / 'protocol.json')
            model_path = core.SOURCE.parent / 'model.py'
            checkpoint = member_protocol / arm / f"epoch-{lock['epoch']:02d}.pt"
            model_args = dict(normalization='batch', objective=cfg['candidate'],
                              detail_family=cfg['detail_family'], backbone='delayed_stride', codec_probe=False)
        else:
            cfg = core.read_json(train_protocol)
            assert cfg['data_sha256'] == source_config['data_sha256']
            assert cfg['epochs'] == 24 and cfg['updates_per_epoch'] == 200
            model_path = directory / 'model.py'
            assert core.digest(model_path) == cfg['code_sha256']['model.py']
            checkpoint = member_protocol / lock['checkpoint']
            model_args = {key: lock[key] for key in ('normalization', 'objective', 'detail_family', 'backbone')}
            assert lock.get('codec_probe', False) is False
        for filename in ('grid_statistics.py', 'texture_statistics.py'):
            assert core.digest(model_path.with_name(filename)) == core.digest(core.SOURCE.parent / filename)
        assert core.digest(checkpoint) == lock['checkpoint_sha256']
        records[name] = {
            'arm': lock['arm'], 'model_args': model_args, 'epoch': lock['epoch'],
            'training_protocol_sha256': lock['protocol_sha256'],
            'initial_weights_sha256': lock['initial_weights_sha256'],
            'checkpoint': str(checkpoint.relative_to(REPO)), 'checkpoint_sha256': lock['checkpoint_sha256'],
            'model': str(model_path.relative_to(REPO)), 'model_sha256': core.digest(model_path),
            'source_lock_sha256': core.digest(lock_path),
        }
    assert len({rec['checkpoint_sha256'] for rec in records.values()}) == len(records)
    assert records[ANCHOR]['checkpoint_sha256'] == grid_lock['checkpoint_sha256']
    return {'members': records, 'shared_manifest_sha256': source_config['data_sha256'],
            'grid16_lock_sha256': core.digest(round22 / 'lock.json'),
            'baseline_thresholds': grid_lock['locked_areas']['grid16']['thresholds'],
            'profiles': list(core.PROFILES), 'anchor_weights': list(ANCHOR_WEIGHTS),
            'code_sha256': core.digest(Path(__file__)),
            'selection': 'maximize mean fake recall over real-recall 75–85% and five profiles; ties by worst profile, native, then fewer members',
            'test_accessed': False}


def load_model(record, device):
    model_path = REPO / record['model']
    assert core.digest(model_path) == record['model_sha256']
    model_spec = importlib.util.spec_from_file_location('frozen_model', model_path)
    module = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(module)
    checkpoint = REPO / record['checkpoint']
    assert core.digest(checkpoint) == record['checkpoint_sha256']
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    for key in ('arm', 'epoch', 'initial_weights_sha256'):
        assert state[key] == record[key]
    assert state['protocol_sha256'] == record['training_protocol_sha256']
    model = module.PixelTexture(**record['model_args']).to(device)
    model.load_state_dict(state['weights'])
    if not hasattr(model, 'codec_probe'):
        model.codec_probe = False
    return model.eval()


@torch.inference_mode()
def score(models, rows, profiles, config, device, workers):
    outputs = {}
    baseline = {}
    for profile in profiles:
        dataset = Evaluation(rows, profile, config, grid_points=4)
        parts = {name: [] for name in models}
        base = []
        for views in loader(dataset, workers=workers, batch=16):
            inputs = views.to(device, non_blocking=True)
            for name, model in models.items():
                logits = model(inputs).float()
                assert torch.isfinite(logits).all()
                parts[name].extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
                if name == ANCHOR:
                    base.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
        outputs[profile] = {name: np.array(values) for name, values in parts.items()}
        baseline[profile] = np.array(base)
    return outputs, baseline


def combine(by_member, weights):
    return expit(sum(weight * by_member[name] for name, weight in weights.items()))


def labels_for(rows):
    return np.array([row['label'] for row in rows])


def choose(rows, margins):
    labels = labels_for(rows)
    profile_rows = []
    companions = [name for name in ROUNDS if name != ANCHOR]
    for count in (1, 2):
        for group in combinations(companions, count):
            for anchor_weight in ANCHOR_WEIGHTS:
                weights = {ANCHOR: anchor_weight, **dict.fromkeys(group, (1 - anchor_weight) / count)}
                bands = {name: core.roc_operating_band(labels, combine(values, weights))
                         for name, values in margins.items()}
                mean = float(np.mean(list(bands.values())))
                profile_rows.append({'weights': weights, 'band': bands, 'mean': mean})
    profile_rows.sort(key=lambda r: (r['mean'], min(r['band'].values()),
                                     r['band']['native'], -len(r['weights'])), reverse=True)
    core.write_json(PROTOCOL / 'selection.json', profile_rows)
    return profile_rows[0]


def compare(rows, baseline, ensemble, baseline_threshold, ensemble_threshold):
    labels = labels_for(rows)
    correct_base = (baseline >= baseline_threshold) == labels
    correct_ensemble = (ensemble >= ensemble_threshold) == labels
    delta = correct_ensemble.astype(float) - correct_base
    draws = np.random.default_rng(20261128).integers(0, len(delta), size=(4000, len(delta)))
    return {'estimate': float(delta.mean()), 'rescued': int((delta > 0).sum()),
            'lost': int((delta < 0).sum()),
            'bootstrap_95_interval': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}


def development(plan, workers, smoke):
    config = core.load_source_protocol(core.SOURCE)
    manifest = core.manifest(core.SOURCE)
    subsets = {role: [r for r in manifest if r['role'] == role]
               for role in ('select', 'calibrate', 'review')}
    assert {role: len(rows) for role, rows in subsets.items()} == {'select': 800, 'calibrate': 400, 'review': 400}
    for rows in subsets.values():
        assert all(row['path'].startswith('dataset-new/dataset/train/') for row in rows)
    device = torch.device('cuda')
    models = {name: load_model(rec, device) for name, rec in plan['members'].items()}
    if smoke:
        rows = subsets['select'][:16]
        _, base = score(models, rows, core.PROFILES, config, device, workers)
        expected = predict(models[ANCHOR], rows, 'native', config, device, workers, grid_points=4)
        np.testing.assert_array_equal(base['native'], expected)
        print(f'GPU smoke passed for {len(models)} members, anchor parity verified', flush=True)
        return

    print('Scoring selection profiles', flush=True)
    margins, base = score(models, subsets['select'], core.PROFILES, config, device, workers)
    chosen = choose(subsets['select'], margins)
    chosen['anchor_band'] = {p: core.roc_operating_band(labels_for(subsets['select']), values)
                             for p, values in base.items()}
    weights = chosen['weights']
    models = {name: models[name] for name in weights}
    print('Selected', json.dumps(chosen), flush=True)
    cal, _ = score(models, subsets['calibrate'], core.PROFILES, config, device, workers)
    ensemble = {p: combine(values, weights) for p, values in cal.items()}
    thresholds, objective = core.calibrate_profiles(labels_for(subsets['calibrate']), ensemble)
    lock = {'weights': weights, 'thresholds': thresholds, 'calibration_objective': objective,
            'plan_sha256': core.digest(PROTOCOL / 'plan.json'), 'selection': chosen,
            'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    rows = subsets['review']
    review, base = score(models, rows, core.PROFILES, config, device, workers)
    report = {}
    for p in core.PROFILES:
        combined = combine(review[p], weights)
        bt, et = plan['baseline_thresholds']['primary'], thresholds['primary']
        report[p] = {'anchor': breakdown(rows, base[p], bt), 'ensemble': breakdown(rows, combined, et),
                     'paired': compare(rows, base[p], combined, bt, et)}
    core.create_json(PROTOCOL / 'review.json', report)
    print('Development lock complete', flush=True)


def evaluate(plan, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json') and lock['test_accessed'] is False
    assert (PROTOCOL / 'review.json').is_file()
    weights = lock['weights']
    assert len(weights) in (2, 3) and weights[ANCHOR] in ANCHOR_WEIGHTS and np.isclose(sum(weights.values()), 1.)
    device = torch.device('cuda')
    models = {name: load_model(plan['members'][name], device) for name in weights}
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    ref_path = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref_path) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref_path)
    ids = [row['image_id'] for row in reference]
    assert len(ids) == len(set(ids)) == 1000
    assert ids == [row['image_id'] for row in core.read_csv(template)]
    assert Counter(row['label'] for row in reference) == {'0': 500, '1': 500}
    assert all('/' not in i for i in ids)
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in reference]
    config = core.load_source_protocol(core.SOURCE)
    margins, baseline = score(models, rows, ('native',), config, device, workers)
    anchor = baseline['native']
    ensemble = combine(margins['native'], weights)
    labels = labels_for(rows)
    bt, et = plan['baseline_thresholds'], lock['thresholds']
    report = {'reference_is_offline_not_official_ground_truth': True,
              'weights': weights, 'thresholds': et, 'anchor': core.measure(labels, anchor, bt),
              'ensemble': core.measure(labels, ensemble, et),
              'paired': compare(rows, anchor, ensemble, bt['primary'], et['primary'])}
    core.create_json(PROTOCOL / 'test_results.json', report)
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], anchor_score=float(a),
             ensemble_score=float(e), anchor_prediction=int(a >= bt['primary']),
             ensemble_prediction=int(e >= et['primary']))
        for row, a, e in zip(rows, anchor, ensemble, strict=True)])
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'development', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    active = lock_inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', active)
        return
    plan = core.read_json(PROTOCOL / 'plan.json')
    assert active == plan
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == 'evaluate':
        evaluate(plan, args.workers)
    else:
        development(plan, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
