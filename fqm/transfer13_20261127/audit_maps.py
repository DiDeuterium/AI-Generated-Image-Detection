"""Train-only audit of within-patch color variation on fixed held-out sources."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'transfer9_20261127'
sys.path.insert(0, str(PARENT))
from experiment import manifest, open_rgb, patches, process  # noqa: E402
from grid_statistics import patch_grid_statistics  # noqa: E402
sys.path.pop(0)
sys.path.insert(0, str(HERE.parent / 'transfer12_20261127'))
from texture_statistics import chroma_detail, pool_features  # noqa: E402
sys.path.pop(0)
from chroma_maps import map_dispersion  # noqa: E402

PROFILES = ('native', 'jpeg_resize', 'canvas_chain')
FAMILIES = (patch_grid_statistics, chroma_detail, map_dispersion)


def render(row, config):
    native = open_rgb(row)
    views = []
    for profile in PROFILES:
        image = native if profile == 'native' else process(native, config['stress_profiles'][profile])
        views.append(patches(image)[[0, 2, 4, 6, 8]])
    return np.stack(views)


def sample(rows):
    rng = np.random.default_rng(31242)
    groups = defaultdict(list)
    for row in rows:
        if row['role'] == 'train':
            groups[row['source']].append(row)
    return [group[i] for _, group in sorted(groups.items())
            for i in rng.choice(len(group), min(200, len(group)), replace=False)]


def main():
    torch.set_num_threads(2)
    protocol = PARENT / 'protocol'
    config = json.loads((protocol / 'protocol.json').read_text())
    rows = sample(manifest(protocol))
    prior = json.loads((HERE.parent / 'transfer12_20261127/feature_audit.json').read_text())
    assert [r['image_id'] for r in rows] == prior['sample_ids']
    labels = np.array([r['label'] for r in rows])
    assert all(r['role'] == 'train' for r in rows)
    print('training samples', len(rows), flush=True)
    folds_path = HERE.parent / 'transfer4_20261127/protocol_retry1/source_folds.json'
    folds = json.loads(folds_path.read_text())
    chunks = [[] for _ in FAMILIES]
    with ThreadPoolExecutor(max_workers=6) as pool, torch.no_grad():
        for start in range(0, len(rows), 16):
            views = torch.as_tensor(np.stack(list(pool.map(partial(render, config=config), rows[start:start+16]))))
            views = views.flatten(0, 1)
            for index, fn in enumerate(FAMILIES):
                chunk = pool_features(fn(views)).numpy()
                chunks[index].append(chunk.reshape(-1, len(PROFILES), chunk.shape[-1]))
            if start % 256 == 0:
                print('rendered', start, flush=True)
    grid, chroma, dispersion = [np.concatenate(group) for group in chunks]
    base = np.concatenate((grid, chroma), axis=-1)
    x = {'grid_chroma': base,
         'grid_chroma_local_dispersion': np.concatenate((base, dispersion), axis=-1)}
    report = {}
    for name, feat in x.items():
        assert np.isfinite(feat).all()
        report[name] = {}
        for fold, split in folds.items():
            held_ids = set(split['heldout_ids'])
            held = np.array([r['image_id'] in held_ids for r in rows])
            fit_y = labels[~held].repeat(len(PROFILES))
            weight = len(fit_y) / (2 * np.bincount(fit_y)[fit_y])
            model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=15,
                l2_regularization=2, min_samples_leaf=20, early_stopping=False, random_state=42)
            model.fit(feat[~held].reshape(-1, feat.shape[-1]), fit_y, sample_weight=weight)
            out = {}
            for index, profile in enumerate(PROFILES):
                scores = model.predict_proba(feat[held, index])[:, 1]
                out[profile] = float(roc_auc_score(labels[held], scores))
            report[name][fold] = out
            if name == 'grid_chroma':
                assert all(abs(v - prior['fold_aurocs'][name][fold][q]) < 1e-12 for q, v in out.items())
        print(name, report[name], flush=True)
    with (HERE / 'feature_audit.json').open('x') as stream:
        json.dump({'training_samples': len(rows), 'profiles': PROFILES, 'sample_ids': [r['image_id'] for r in rows],
                   'fold_aurocs': report}, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
