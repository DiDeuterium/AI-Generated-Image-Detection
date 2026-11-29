"""Score both frozen round 26 arms against the existing offline reference."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

training_spec = importlib.util.spec_from_file_location(
    'round26_training', Path(__file__).with_name('experiment.py'))
training = importlib.util.module_from_spec(training_spec)
training_spec.loader.exec_module(training)
round22 = training.round22
ARMS, PROTOCOL, SOURCE = training.ARMS, training.PROTOCOL, training.SOURCE

config = training.locked_config()
signature = round22.digest(PROTOCOL / 'protocol.json')
review = round22.read_json(PROTOCOL / 'comparison.json')
assert review['test_accessed'] is False
assert set(review['arms']) == set(ARMS)
models, locks = {}, {}
device = torch.device('cuda')
assert torch.cuda.is_available()
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

development = [row for row in round22.manifest(SOURCE) if row['role'] == 'review'][:16]
for arm in ARMS:
    run = PROTOCOL / 'full' / arm
    lock_path = run / 'lock.json'
    lock = round22.read_json(lock_path)
    assert lock['protocol_sha256'] == signature and lock['arm'] == arm
    assert lock['test_accessed'] is False
    assert lock['epoch'] == review['arms'][arm]['epoch']
    assert lock['thresholds']['primary'] == review['arms'][arm]['threshold']
    checkpoint = run / f"epoch-{lock['epoch']:02d}.pt"
    assert round22.digest(checkpoint) == lock['checkpoint_sha256']
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    for key in ('protocol_sha256', 'arm', 'epoch', 'initial_weights_sha256'):
        assert state[key] == lock[key]
    model = training.new_model(config).to(device)
    model.load_state_dict(state['weights'])
    frozen_scores = round22.read_csv(run / 'review_scores.csv')[:16]
    assert [row['image_id'] for row in frozen_scores] == [row['image_id'] for row in development]
    replay = training.predict(model, development, 'native', config, device, grid_points=config['grid_points'])
    np.testing.assert_array_equal(replay, [float(row['native']) for row in frozen_scores])
    models[arm] = model
    locks[arm] = dict(lock, lock_sha256=round22.digest(lock_path))
    print(f'{arm}: frozen checkpoint and GPU review replay verified', flush=True)

round22.create_json(PROTOCOL / 'test_evaluation_started.json',
                    {'locks': locks, 'selection_after_test_forbidden': True})
checks = round22.read_json(SOURCE / 'data_checks.json')['reference_check']
reference_path = round22.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
template_path = round22.DATA / 'sample_submission.csv'
assert round22.digest(reference_path) == checks['reference_sha256']
assert round22.digest(template_path) == checks['template_sha256']
reference = round22.read_csv(reference_path)
ids = [row['image_id'] for row in reference]
assert len(ids) == len(set(ids)) == 1000
assert ids == [row['image_id'] for row in round22.read_csv(template_path)]
assert Counter(row['label'] for row in reference) == {'0': 500, '1': 500}
assert all('/' not in image_id for image_id in ids)

rows = [dict(image_id=image_id, path=f'dataset-new/dataset/test/{image_id}', label=int(row['label']))
        for image_id, row in zip(ids, reference, strict=True)]
labels = np.array([row['label'] for row in rows])
report = {'n': len(labels), 'reference_is_offline_not_official_ground_truth': True,
          'reference_sha256': checks['reference_sha256'], 'arms': {}}
correct = {}
for arm in ARMS:
    scores = training.predict(models[arm], rows, 'native', config, device, grid_points=config['grid_points'])
    results = round22.measure(labels, scores, locks[arm]['thresholds'])
    correct[arm] = (scores >= locks[arm]['thresholds']['primary']) == labels
    report['arms'][arm] = dict(results, epoch=locks[arm]['epoch'], correct=int(correct[arm].sum()),
                               lock_sha256=locks[arm]['lock_sha256'])
    round22.write_csv(PROTOCOL / 'full' / arm / 'test_scores.csv',
                      [dict(image_id=row['image_id'], label=row['label'], score=float(score),
                            prediction=int(score >= locks[arm]['thresholds']['primary']))
                       for row, score in zip(rows, scores, strict=True)])
delta = correct['canonical_crop'].astype(float) - correct['control']
draws = np.random.default_rng(20261128).integers(0, len(delta), size=(4000, len(delta)))
report['paired_accuracy_gain'] = {
    'estimate': float(delta.mean()), 'rescued': int((delta > 0).sum()), 'lost': int((delta < 0).sum()),
    'bootstrap_95_interval': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
}
round22.create_json(PROTOCOL / 'test_results.json', report)
print(json.dumps(report, indent=2), flush=True)
