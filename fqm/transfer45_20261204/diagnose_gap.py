"""Check that a gap-filled validation view reproduces the test difficulty.

Training fakes only exist at source min side 128/256/512/1024, while the test
contains 138 fakes at 401--460 (mostly 450) and 211 reals at 461--500 (mostly
500).  Here the fake_512 renders are downscaled to a sampled side in 400--512
(the source is the 512 PNG itself, so this is source-faithful), while every
other group keeps its native side.  q75/4:2:0 is applied at the sampled side.

If the control model's AUROC on this view drops from 0.99 (native) to roughly
the test level (0.85), the view can be used for epoch selection.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent / 'transfer21_20261128'
sys.path.insert(0, str(CORE_DIR))
_spec = importlib.util.spec_from_file_location('core21', CORE_DIR / 'experiment.py')
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
from model import PixelTexture  # noqa: E402

REPO = core.REPO
LANCZOS = Image.Resampling.LANCZOS
QUADRANTS = ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
GROUP_RANGE = {
    'real_w500': (333, 430), 'real_mid': (329, 550), 'real_small': (108, 284),
    'real_large': (801, 1200),
    'fake_native_128': (128, 128), 'fake_native_256': (256, 256),
    'fake_native_512': (400, 512), 'fake_native_1024': (1024, 1024),
}
MODELS = {
    'control': (CORE_DIR / 'protocol/history_control/epoch-22.pt',
                dict(objective='patch_evidence', detail_family='chroma', backbone='delayed_stride')),
    'group_matched': (HERE.parent / 'transfer44_20261204/protocol/group_matched/group_matched/epoch-22.pt',
                      dict(objective='patch_evidence', detail_family='chroma', backbone='delayed_stride')),
}


REAL_MID_RANGES = ((329, 430), (461, 550))


def side(row, draw):
    rng = np.random.default_rng(core.seed_int('side-v1', 42, 75, 0, 0, draw, row['image_id']))
    if row['source'] == 'real_mid':
        lo, hi = REAL_MID_RANGES[int(rng.integers(len(REAL_MID_RANGES)))]
        return int(round(rng.uniform(lo, hi)))
    lo, hi = GROUP_RANGE[row['source']]
    if lo == hi:
        return lo
    return int(round(rng.uniform(lo, hi)))


def chain(image, s):
    mid = image.resize((s, s), LANCZOS)
    mid = core.jpeg(mid, 75, 2)
    return mid.resize((512, 512), LANCZOS)


@torch.inference_mode()
def scorer(model, device, views):
    model.eval()
    grid16, quadrant = [], []
    partition = torch.tensor(QUADRANTS, device=device)
    for image in views:
        patches = core.patches(image, grid_points=4)
        inputs = torch.from_numpy(patches).unsqueeze(0).to(device)
        baseline = model(inputs).float().softmax(dim=1)[:, 1]
        bags = inputs[:, partition].flatten(0, 1)
        local = model(bags).float().softmax(dim=1)[:, 1].reshape(1, 4)
        grid16.append(float(baseline[0]))
        quadrant.append(float(.5 * (baseline[0] + local.mean())))
    return np.asarray(grid16), np.asarray(quadrant)


def main():
    assert torch.cuda.is_available(), 'run on the Slurm GPU'
    device = torch.device('cuda')
    torch.set_num_threads(4)
    rows = [r for r in core.manifest(CORE_DIR / 'protocol') if r['role'] == 'select']
    labels = np.array([r['label'] for r in rows])
    views, sides = [], []
    for row in rows:
        s = side(row, 1)
        sides.append(s)
        views.append(chain(core.open_rgb(row), s))
    sides = np.array(sides)
    report = {'n': len(rows), 'sides': {'mean': float(sides.mean()),
                                        'fake_mean': float(sides[labels == 1].mean()),
                                        'real_mean': float(sides[labels == 0].mean())},
              'models': {}}
    for name, (checkpoint, kwargs) in MODELS.items():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model = PixelTexture(**kwargs).to(device)
        model.load_state_dict(state['weights'])
        grid16, quadrant = scorer(model, device, views)
        entry = {}
        for scorer_name, scores in (('grid16', grid16), ('quadrant_mean', quadrant)):
            entry[scorer_name] = {'auroc': float(__import__('sklearn.metrics',
                                                           fromlist=['roc_auc_score']).roc_auc_score(labels, scores))}
        # accuracy by sampled-side band, to mirror the test error table
        bands = {}
        for lo, hi in ((0, 400), (401, 460), (461, 500), (501, 2000)):
            mask = (sides >= lo) & (sides <= hi)
            if mask.sum() < 4:
                continue
            bands[f'{lo}-{hi}'] = {'n': int(mask.sum()), 'reals': int((labels[mask] == 0).sum()),
                                   'fakes': int((labels[mask] == 1).sum())}
        entry['by_side_band'] = bands
        report['models'][name] = entry
        print(json.dumps({'model': name, **entry}), flush=True)
    (HERE / 'diagnose_gap.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
