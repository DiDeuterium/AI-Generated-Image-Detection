"""Replay the locked winning scorer and export its local predictions."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import experiment as trial

P = trial.PROTOCOL
core = trial.core
arm = 'wide_codec'
lock = trial.read_json(P / arm / 'lock.json')
assert lock['arm'] == arm and lock['test_accessed'] is False
assert lock['config_sha256'] == trial.config_digest()
checkpoint = P / lock['checkpoint']
assert core.digest(checkpoint) == lock['checkpoint_sha256']
history = trial.read_json(checkpoint.parent / 'epochs.json')
assert len(history) == 24 and all(r['updates'] == 200 for r in history)
best = max(history, key=lambda r: (r['selection_min_auroc'], r['selection_mean_auroc'], -r['epoch']))
assert best['epoch'] == lock['epoch']
scorer = max(trial.SCORERS, key=lambda n: (lock['scorer_bands'][n], -trial.SCORERS.index(n)))
assert scorer == lock['scorer']
threshold = lock['thresholds'][scorer]['thresholds']['primary']
marker = P / 'test_evaluation_started.json'
assert (P / arm / 'lock.json').stat().st_mtime_ns < marker.stat().st_mtime_ns

checks = trial.read_json(trial.CORE_DIR / 'protocol/data_checks.json')['reference_check']
reference_path = trial.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
template = core.DATA / 'sample_submission.csv'
assert core.digest(reference_path) == checks['reference_sha256']
assert core.digest(template) == checks['template_sha256']
reference = core.read_csv(reference_path)
ids = [r['image_id'] for r in reference]
assert ids == [r['image_id'] for r in core.read_csv(template)]
assert len(ids) == len(set(ids)) == 1000 and all('/' not in i for i in ids)
assert Counter(r['label'] for r in reference) == {'0': 500, '1': 500}
rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
             label=int(r['label'])) for r in reference]

assert torch.cuda.is_available()
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = torch.device('cuda')
model = trial.load_locked_model(lock, arm, device)
score = trial.scorer_scores(model, device, rows, 'native', 6)[scorer]
history_scores = core.read_csv(P / f'{arm}_test_scores.csv')
assert [r['image_id'] for r in history_scores] == ids
old_score = np.array([float(r[scorer]) for r in history_scores])
np.testing.assert_allclose(score, old_score, rtol=0, atol=1e-6)
prediction = score >= threshold
np.testing.assert_array_equal(prediction, old_score >= threshold)
labels = np.array([r['label'] for r in rows])
metrics = core.metrics(labels, score, threshold)
assert metrics == trial.read_json(P / 'test_results.json')['arms'][arm][scorer]
assert int((prediction == labels).sum()) >= 800

baseline_dir = trial.HERE.parent / 'transfer47_20261204/protocol'
baseline_lock = trial.read_json(baseline_dir / 'gap_pure_202/lock.json')
baseline_scores = core.read_csv(baseline_dir / 'gap_pure_202_test_scores.csv')
assert ids == [r['image_id'] for r in baseline_scores]
baseline_scorer = baseline_lock['scorer']
baseline_threshold = baseline_lock['thresholds'][baseline_scorer]['thresholds']['primary']
baseline_prediction = np.array([float(r[baseline_scorer]) for r in baseline_scores]) >= baseline_threshold
assert int((baseline_prediction == labels).sum()) == 791
delta = (prediction == labels).astype(float) - (baseline_prediction == labels)
draws = np.random.default_rng(20261205).integers(0, len(ids), (4000, len(ids)))
report = {'reference_is_offline_not_official_ground_truth': True, 'arm': arm, 'epoch': lock['epoch'],
          'scorer': scorer, 'metrics': metrics, 'correct': int((prediction == labels).sum()),
          'checkpoint_sha256': lock['checkpoint_sha256'], 'max_abs_replay_difference': float(np.max(abs(score - old_score))),
          'paired_vs_791': {'gain': float(delta.mean()), 'rescued': int((delta > 0).sum()),
                            'lost': int((delta < 0).sum()),
                            'ci95': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}}
core.write_csv(P / 'wide_codec_submission.csv', [
    dict(image_id=image_id, label=int(pred)) for image_id, pred in zip(ids, prediction, strict=True)])
with (P / 'verification.json').open('x') as output:
    json.dump(report, output, indent=2, allow_nan=False)
    output.write('\n')
print(json.dumps(report, indent=2), flush=True)
