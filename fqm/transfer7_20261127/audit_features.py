"""Training-only ablation of the fourth-round pixel-statistics probe."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
FQM = HERE.parent
PARENT = FQM / 'transfer4_20261127/protocol_retry1'
FAMILIES = {
    'sharpness': ['laplacian', 'gray_std', 'lap_norm'],
    'sampling': ['parity', 'block8', 'nyq', 'high'],
    'color': ['sat', 'clip_low', 'clip_high', 'rgb_mean', 'rgb_std'],
}


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def vector(row, keys):
    values = []
    for key in keys:
        value = json.loads(row[key])
        values.extend(value if isinstance(value, list) else [value])
    return values


def main(output, detail):
    folds = json.loads((PARENT / 'source_folds.json').read_text())
    rows = [r for r in csv_rows(PARENT / 'manifest.csv') if r['role'] == 'train']
    byid = {r['image_id']: i for i, r in enumerate(rows)}
    assert len(byid) == len(rows) == 6400
    audits = {r['image_id']: r for r in csv_rows(FQM / 'runs/audit_new_20261125/images.csv')
              if r['image_id'] in byid}
    assert audits.keys() == byid.keys()
    y = np.array([int(r['label']) for r in rows])
    sources = np.array([r['source'] for r in rows])
    specs = dict(FAMILIES)
    specs['all'] = sum(FAMILIES.values(), [])
    specs['color_sampling'] = FAMILIES['color'] + FAMILIES['sampling']
    specs['sharpness_color'] = FAMILIES['sharpness'] + FAMILIES['color']
    if detail:
        specs = {
            'grid': ['parity', 'block8'],
            'spectral': ['nyq', 'high'],
            'nyquist': ['nyq'],
            'broadband': ['high'],
            'color_spectral': FAMILIES['color'] + ['nyq', 'high'],
        }
    report = {}
    for name, keys in specs.items():
        x = np.asarray([vector(audits[r['image_id']], keys) for r in rows])
        assert np.isfinite(x).all()
        report[name] = {}
        for fold, split in folds.items():
            fit, held = (np.array([byid[key] for key in split[k]]) for k in ('fit_ids', 'heldout_ids'))
            assert len(np.intersect1d(fit, held)) == 0 and len(fit) + len(held) == len(rows)
            model = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=15,
                l2_regularization=2, min_samples_leaf=25, early_stopping=False, random_state=42)
            labels = y[fit]
            weights = len(labels) / (2 * np.bincount(labels)[labels])
            model.fit(x[fit], labels, sample_weight=weights)
            scores = model.predict_proba(x[held])[:, 1]
            truth = y[held]
            results = {'auroc': float(roc_auc_score(truth, scores))}
            src = sources[held]
            for real in sorted(set(src[truth == 0])):
                for fake in sorted(set(src[truth == 1])):
                    mask = (src == real) | (src == fake)
                    results[f'{fake} vs {real}'] = float(roc_auc_score(truth[mask], scores[mask]))
            report[name][fold] = results
        print(name, {k: round(v['auroc'], 4) for k,v in report[name].items()}, flush=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detail', action='store_true')
    args = parser.parse_args()
    main(HERE / ('spectral_audit.json' if args.detail else 'feature_audit.json'), args.detail)
