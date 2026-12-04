"""Are source-based q75 views a faithful simulation of the test domain?

The test renders are ``source(q75/4:2:0) -> center crop square -> Lanczos 512``.
For a select-role dataset-new image we know its official source file through
``dataset-new/train_mapping.csv``.  Re-encoding that source at q75 and rendering
it exactly like the test pipeline gives the *same* operation the test set went
through, without any random side sampling.

If a model's AUROC on these views matches its test AUROC, the simulation is
faithful and can be used for training / calibration in later rounds.  This script
only reads training sources, select labels and locked checkpoints; it never
touches the test images or test labels.
"""
import csv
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
MODELS = {
    'control': (CORE_DIR / 'protocol/history_control/epoch-22.pt',
                dict(objective='patch_evidence', detail_family='chroma', backbone='delayed_stride')),
    'group_matched': (HERE.parent / 'transfer44_20261204/protocol/group_matched/group_matched/epoch-22.pt',
                      dict(objective='patch_evidence', detail_family='chroma', backbone='delayed_stride')),
}


def source_view(path, quality=75):
    image = Image.open(path).convert('RGB')
    image = core.jpeg(image, quality, 2)
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((512, 512), LANCZOS)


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
    mapping = {r['image_id']: r for r in csv.DictReader(open(REPO / 'dataset-new/train_mapping.csv'))}
    labels = np.array([r['label'] for r in rows])
    views = []
    groups = []
    for row in rows:
        meta = mapping[row['image_id']]
        folder = '0_real' if row['label'] == 0 else '1_fake'
        views.append(source_view(REPO / 'dataset/dataset/train' / folder / meta['old_image_id']))
        groups.append(meta['group'])
    report = {'n': len(rows), 'models': {}}
    for name, (checkpoint, kwargs) in MODELS.items():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model = PixelTexture(**kwargs).to(device)
        model.load_state_dict(state['weights'])
        grid16, quadrant = scorer(model, device, views)
        entry = {}
        for scorer_name, scores in (('grid16', grid16), ('quadrant_mean', quadrant)):
            entry[scorer_name] = {'auroc': float(__import__('sklearn.metrics',
                                                           fromlist=['roc_auc_score']).roc_auc_score(labels, scores))}
        by_group = {}
        for group in sorted(set(groups)):
            mask = np.array([g == group for g in groups])
            if mask.sum() < 4 or labels[mask].min() == labels[mask].max():
                continue
            by_group[group] = {'n': int(mask.sum()),
                               'auroc_quadrant': float(__import__('sklearn.metrics',
                                                                  fromlist=['roc_auc_score']).roc_auc_score(
                                   labels[mask], quadrant[mask]))}
        entry['by_group'] = by_group
        report['models'][name] = entry
        print(json.dumps({'model': name, **entry}), flush=True)
    (HERE / 'diagnose_source.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
