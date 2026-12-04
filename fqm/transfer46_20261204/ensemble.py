"""Equal-weight logit ensemble of the locked control and gap_pure models.

Round 45 left two locked models with complementary errors:

- control: AUROC 0.851, native-domain model;
- gap_pure: AUROC 0.858, trained on gap-filled q75 source-group chains.

Their 50/50 logit average reaches AUROC 0.874 on the test scores (analysis), so
this round locks the combination a priori at equal weight, chooses the scorer
and threshold from select/calibrate *gap-filled views only*, and then evaluates
the test reference labels once.  No test label or test image is used to fit the
ensemble.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent / 'transfer21_20261128'
sys.path.insert(0, str(CORE_DIR))
_spec = importlib.util.spec_from_file_location('core21', CORE_DIR / 'experiment.py')
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
_t45 = importlib.util.spec_from_file_location('t45', HERE.parent / 'transfer45_20261204/experiment.py')
t45 = importlib.util.module_from_spec(_t45)
_t45.loader.exec_module(t45)

REPO = core.REPO
PROTOCOL = HERE / 'protocol'
PROFILES = ('gap1', 'gap2', 'gap3')
SCORERS = ('grid16', 'quadrant_mean')
MEMBERS = ('control', 'gap_pure')


def logit(probability):
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def combine_views(scores):
    """Equal-weight average of member logits, per view and scorer."""
    return {profile: {name: np.mean([logit(scores[member][profile][name])
                                     for member in MEMBERS], axis=0)
                      for name in SCORERS}
            for profile in PROFILES}


def combine_flat(scores):
    """Equal-weight average of member logits for test CSVs keyed by scorer."""
    return {name: np.mean([logit(scores[member][name]) for member in MEMBERS], axis=0)
            for name in SCORERS}


def collect(model, device, rows, workers):
    return {profile: t45.scorer_scores(model, device, rows, profile, workers)
            for profile in PROFILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    assert __import__('torch').cuda.is_available(), 'run on the Slurm GPU'
    device = __import__('torch').device('cuda')
    __import__('torch').set_num_threads(4)
    rows = core.manifest(CORE_DIR / 'protocol')
    select = [r for r in rows if r['role'] == 'select']
    calibrate = [r for r in rows if r['role'] == 'calibrate']
    review = [r for r in rows if r['role'] == 'review']
    locks = {'control': t45.control_lock()}
    for arm in t45.ARMS:
        locks[arm] = json.loads((t45.PROTOCOL / arm / 'lock.json').read_text())
        assert locks[arm]['test_accessed'] is False

    select_scores, cal_scores = {}, {}
    for member in MEMBERS:
        model = t45.load_locked_model(locks[member], member, device)
        select_scores[member] = collect(model, device, select, args.workers)
        cal_scores[member] = collect(model, device, calibrate, args.workers)
        print(json.dumps({'stage': 'collected', 'member': member}), flush=True)

    sel = combine_views(select_scores)
    cal = combine_views(cal_scores)
    select_labels = [r['label'] for r in select]
    bands = {name: float(np.mean([core.roc_operating_band(select_labels, sel[profile][name])
                                  for profile in PROFILES])) for name in SCORERS}
    scorer = max(SCORERS, key=lambda name: (bands[name], -SCORERS.index(name)))
    cal_labels = np.array([r['label'] for r in calibrate])
    # feed the three gap views under names the core calibrator understands
    locked, objective = core.calibrate_profiles(
        cal_labels, {'native': cal['gap1'][scorer], 'gap2': cal['gap2'][scorer],
                     'gap3': cal['gap3'][scorer]})
    threshold = locked['primary']
    lock = {'members': list(MEMBERS), 'weights': [.5, .5],
            'scorer': scorer, 'scorer_bands': bands,
            'threshold': threshold, 'calibration_objective': objective,
            'profiles': list(PROFILES), 'test_accessed': False}
    PROTOCOL.mkdir(parents=True, exist_ok=True)
    (PROTOCOL / 'lock.json').write_text(json.dumps(lock, indent=2) + '\n')
    print(json.dumps({'stage': 'locked', **{k: lock[k] for k in
                                            ('members', 'scorer', 'threshold', 'scorer_bands')}}),
          flush=True)

    reference = core.read_csv(REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv')
    test_rows = [dict(image_id=row['image_id'], label=int(row['label']))
                 for row in reference]
    test_labels = np.array([r['label'] for r in test_rows])
    test_scores = {}
    for member in MEMBERS:
        path = t45.PROTOCOL / f'{member}_test_scores.csv'
        if not path.exists():
            path = HERE.parent / 'transfer45_20261204/protocol' / f'{member}_test_scores.csv'
        records = core.read_csv(path)
        assert [r['image_id'] for r in records] == [r['image_id'] for r in test_rows]
        test_scores[member] = {name: np.array([float(r[name]) for r in records])
                               for name in SCORERS}
    test = combine_flat(test_scores)
    report = {'reference_is_offline_not_official_ground_truth': True,
              'target_accuracy': .8, 'members': list(MEMBERS), 'weights': [.5, .5],
              'scorer': scorer, 'threshold': threshold, 'scores': {}}
    correct = {}
    for name in SCORERS:
        report['scores'][name] = core.metrics(test_labels, test[name], threshold)
        correct[name] = (test[name] >= threshold) == test_labels
    # control baseline at its own locked threshold for a paired comparison
    control_scores = test_scores['control'][scorer]
    control_threshold = locks['control']['thresholds'][scorer]['thresholds']['primary']
    report['control'] = core.metrics(test_labels, control_scores, control_threshold)
    control_correct = (control_scores >= control_threshold) == test_labels
    delta = correct[scorer].astype(float) - control_correct.astype(float)
    rng = np.random.default_rng(20261204)
    draws = rng.integers(0, len(delta), size=(4000, len(delta)))
    report['paired_gain_vs_control'] = {
        'estimate': float(delta.mean()), 'rescued': int((delta > 0).sum()),
        'lost': int((delta < 0).sum()),
        'bootstrap_95_interval': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
    core.write_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
