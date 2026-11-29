"""Calibrate and compare 9 vs 16 crops with the same locked model weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_curve
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'transfer21_20261128'
SOURCE = PREVIOUS / 'protocol'
sys.path.insert(0, str(PREVIOUS))
from experiment import (DATA, PROFILES, REPO, PixelTexture, calibrate_profiles, digest,
                        load_protocol as load_source_protocol, manifest, metrics, predict,
                        read_csv, roc_operating_band, write_csv, write_json)
sys.path.pop(0)


def read_json(path):
    return json.loads(path.read_text())


def create_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def freeze(protocol):
    config = load_source_protocol(SOURCE)
    history = SOURCE / 'history_control' / 'lock.json'
    lock = read_json(history)
    audit = read_json(SOURCE / 'grid_audit.json')
    assert audit['test_accessed'] is False and set(audit['roles']) == {'select', 'review'}
    assert lock['codec_probe'] is False and audit['checkpoint_sha256'] == lock['checkpoint_sha256']
    assert digest(SOURCE / lock['checkpoint']) == lock['checkpoint_sha256']
    data = {
        'source_protocol_sha256': digest(SOURCE / 'protocol.json'),
        'source_lock_sha256': digest(history),
        'checkpoint_sha256': lock['checkpoint_sha256'],
        'grid_audit_sha256': digest(SOURCE / 'grid_audit.json'),
        'code_sha256': {name: digest(HERE / name) for name in ('experiment.py', 'job.sbatch')},
        'grid_points': {'grid9': 3, 'grid16': 4},
        'calibration': config['calibration'],
        'grid_choice': 'fixed before calibration from validation-only grid audit',
    }
    create_json(protocol / 'protocol.json', data)
    print(json.dumps({'stage': 'frozen', 'protocol_sha256': digest(protocol / 'protocol.json')}),
          flush=True)


def load_config(protocol):
    spec = read_json(protocol / 'protocol.json')
    for name, fingerprint in spec['code_sha256'].items():
        assert digest(HERE / name) == fingerprint
    assert spec['source_protocol_sha256'] == digest(SOURCE / 'protocol.json')
    config = load_source_protocol(SOURCE)
    history = SOURCE / 'history_control' / 'lock.json'
    assert spec['source_lock_sha256'] == digest(history)
    base = read_json(history)
    assert base['codec_probe'] is False
    assert digest(SOURCE / base['checkpoint']) == spec['checkpoint_sha256'] == base['checkpoint_sha256']
    assert spec['grid_points'] == {'grid9': 3, 'grid16': 4}
    return spec, config, base


def load_model(lock):
    assert torch.cuda.is_available(), 'Use the Slurm GPU'
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PixelTexture(normalization=lock['normalization'], objective=lock['objective'],
                         detail_family=lock['detail_family'], backbone=lock['backbone']).to(device)
    state = torch.load(SOURCE / lock['checkpoint'], map_location=device, weights_only=True)
    assert state['protocol_sha256'] == lock['original_checkpoint_protocol_sha256']
    assert state['epoch'] == lock['epoch'] and state['backbone'] == lock['backbone']
    model.load_state_dict(state['weights'])
    return model, device


def measure(labels, scores, thresholds):
    result = {name: metrics(labels, scores, value) for name, value in thresholds.items()}
    result['argmax'] = metrics(labels, scores, np.nextafter(.5, np.inf))
    result['argmax'].update(threshold=.5, fake_operator='>')
    fpr, tpr, _ = roc_curve(labels, scores)
    result['roc_fake_recall_at_real_recall'] = {
        str(target): float(np.interp(1 - target, fpr, tpr)) for target in (.8, .9)
    }
    result['operating_band_fake_recall'] = roc_operating_band(labels, scores)
    return result


def calibrate(protocol, workers, smoke=False):
    spec, config, base = load_config(protocol)
    model, device = load_model(base)
    rows = manifest(SOURCE)
    calibration = [row for row in rows if row['role'] == 'calibrate']
    assert Counter(row['label'] for row in calibration) == {0: 200, 1: 200}
    if smoke:
        calibration = [row for row in calibration if row['label'] == 0][:8] + [
            row for row in calibration if row['label'] == 1][:8]
    labels = np.array([row['label'] for row in calibration])
    grid = spec['grid_points']['grid16']
    scores = {profile: predict(model, calibration, profile, config, device, workers, grid_points=grid)
              for profile in PROFILES}
    thresholds, objective = calibrate_profiles(labels, scores)
    if smoke:
        native9 = predict(model, calibration, 'native', config, device, workers, grid_points=3)
        assert len(native9) == len(scores['native']) == 16
        assert np.isfinite(list(thresholds.values())).all()
        print(json.dumps({'stage': 'gpu_smoke_passed', 'gpu': torch.cuda.get_device_name(),
                          'profiles': list(scores), 'grid16_peak_bytes': torch.cuda.max_memory_allocated(device)}),
              flush=True)
        return
    lock = {
        'protocol_sha256': digest(protocol / 'protocol.json'),
        'checkpoint_sha256': base['checkpoint_sha256'],
        'source_lock_sha256': spec['source_lock_sha256'],
        'calibration_role': 'calibrate',
        'calibration_images': len(calibration),
        'calibration_objective': objective,
        'locked_areas': {
            'grid9': {'grid_points': spec['grid_points']['grid9'], 'thresholds': base['thresholds']},
            'grid16': {'grid_points': grid, 'thresholds': thresholds},
        },
        'test_accessed': False,
    }
    create_json(protocol / 'lock.json', lock)
    write_json(protocol / 'calibration.json',
               {profile: measure(labels, score, thresholds) for profile, score in scores.items()})
    review = [row for row in rows if row['role'] == 'review']
    review_labels = np.array([row['label'] for row in review])
    assert Counter(review_labels.tolist()) == {0: 200, 1: 200}
    report = {}
    for arm, arm_lock in lock['locked_areas'].items():
        report[arm] = {
            profile: measure(review_labels, predict(model, review, profile, config, device, workers,
                                                     grid_points=arm_lock['grid_points']),
                             arm_lock['thresholds'])
            for profile in PROFILES
        }
    write_json(protocol / 'review.json', report)
    print(json.dumps({'stage': 'calibrated_locked_reviewed', 'thresholds': thresholds,
                      'grid16_native_review': report['grid16']['native']['primary']}), flush=True)


def evaluate(protocol, workers):
    spec, config, base = load_config(protocol)
    lock_path = protocol / 'lock.json'
    locked = read_json(lock_path)
    assert locked['protocol_sha256'] == digest(protocol / 'protocol.json')
    assert locked['checkpoint_sha256'] == base['checkpoint_sha256']
    assert locked['source_lock_sha256'] == spec['source_lock_sha256']
    assert locked['calibration_role'] == 'calibrate' and locked['calibration_images'] == 400
    assert locked['test_accessed'] is False
    arms = locked['locked_areas']
    assert {arm: value['grid_points'] for arm, value in arms.items()} == spec['grid_points']
    assert arms['grid9']['thresholds'] == base['thresholds']
    assert set(arms['grid16']['thresholds']) == set(base['thresholds'])
    assert all(np.isfinite(v) for v in arms['grid16']['thresholds'].values())
    model, device = load_model(base)
    checks = read_json(SOURCE / 'data_checks.json')['reference_check']
    reference_path = REPO / 'fqm' / 'submissions' / 'exp-new-id-mapped-20261125.csv'
    template_path = DATA / 'sample_submission.csv'
    assert digest(reference_path) == checks['reference_sha256']
    assert digest(template_path) == checks['template_sha256']
    reference = read_csv(reference_path)
    ids = [row['image_id'] for row in reference]
    assert len(ids) == len(set(ids)) == 1000
    assert ids == [row['image_id'] for row in read_csv(template_path)]
    assert Counter(row['label'] for row in reference) == {'0': 500, '1': 500}
    create_json(protocol / 'test_evaluation_started.json', {'lock_sha256': digest(lock_path)})
    rows = [{'image_id': row['image_id'], 'path': str(
        (DATA / 'dataset/test' / row['image_id']).relative_to(REPO)), 'label': int(row['label'])}
        for row in reference]
    labels = np.array([row['label'] for row in rows])
    report = {'n': len(labels), 'reference_is_offline_not_official_ground_truth': True,
              'checkpoint_sha256': base['checkpoint_sha256'], 'arms': {}}
    correct = {}
    for arm, arm_lock in arms.items():
        torch.cuda.synchronize(device)
        start = time.monotonic()
        scores = predict(model, rows, 'native', config, device, workers,
                         grid_points=arm_lock['grid_points'])
        torch.cuda.synchronize(device)
        result = measure(labels, scores, arm_lock['thresholds'])
        result['seconds'] = time.monotonic() - start
        result['gap_to_target_percentage_points'] = (0.8 - result['primary']['accuracy']) * 100
        report['arms'][arm] = result
        predicted = scores >= arm_lock['thresholds']['primary']
        correct[arm] = predicted == labels
        write_csv(protocol / f'{arm}_test_scores.csv',
                  [dict(image_id=row['image_id'], label=row['label'], score=float(score), prediction=int(pred))
                   for row, score, pred in zip(rows, scores, predicted, strict=True)])
    delta = correct['grid16'].astype(float) - correct['grid9'].astype(float)
    draws = np.random.default_rng(20261128).integers(0, len(delta), size=(4000, len(delta)))
    report['paired_accuracy_gain'] = {
        'estimate': float(delta.mean()),
        'bootstrap_95_interval': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
    }
    write_json(protocol / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'calibrate', 'evaluate'))
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke and args.command != 'calibrate':
        parser.error('--smoke requires calibrate')
    if args.command == 'freeze':
        freeze(args.protocol)
    elif args.command == 'calibrate':
        calibrate(args.protocol, args.workers, args.smoke)
    else:
        evaluate(args.protocol, args.workers)


if __name__ == '__main__':
    main()
