"""Blend the verified average with independently optimized wider-codec models."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R66 = HERE.parent / 'transfer66_20261205'
SOURCES = {'wide_sam': HERE.parent / 'transfer70_20261205',
           'wide_patch_supervision': HERE.parent / 'transfer72_20261205'}
spec = importlib.util.spec_from_file_location('average66', R66 / 'experiment.py')
average = importlib.util.module_from_spec(spec)
spec.loader.exec_module(average)
blend, core, shared, train = average.blend, average.core, average.shared, average.train
P = HERE / 'protocol'
ANCHOR = average.ANCHOR
MEMBERS = tuple(SOURCES)
WEIGHTS = {ANCHOR: .6, 'wide_sam': .2, 'wide_patch_supervision': .2}


def recipe():
    files = (Path(__file__), HERE / 'job.sbatch', R66 / 'experiment.py',
             R66 / 'protocol/plan.json', R66 / 'protocol/lock.json',
             R66 / 'protocol/weights.json', *[path / 'experiment.py' for path in SOURCES.values()])
    return {'weights': WEIGHTS, 'scorers': 'each member uses its own locked scorer',
            'profiles': list(blend.PROFILES),
            'files': {str(p.relative_to(train.REPO)): core.digest(p) for p in files},
            'test_accessed': False}


def inputs():
    anchor, locks, _ = average.inputs()
    assert anchor == shared.read(R66 / 'protocol/plan.json')
    anchor_lock = shared.read(R66 / 'protocol/lock.json')
    anchor_path = R66 / 'protocol/average.pt'
    anchor_sha = core.digest(anchor_path)
    assert anchor_sha == shared.read(R66 / 'protocol/weights.json')['sha256']
    model_records = {ANCHOR: {'checkpoint': str(anchor_path.relative_to(train.REPO)),
                              'sha256': anchor_sha, 'thresholds': anchor_lock['thresholds']}}
    bundles = {}
    for name in MEMBERS:
        source = SOURCES[name]
        lock_path = source / 'protocol' / name / 'lock.json'
        lock = shared.read(lock_path)
        assert lock['arm'] == name and lock['test_accessed'] is False
        path = source / 'protocol' / lock['checkpoint']
        assert core.digest(path) == lock['checkpoint_sha256']
        bundles[name] = path
        locks[name] = lock
        model_records[name] = {'checkpoint': str(path.relative_to(train.REPO)),
                               'sha256': lock['checkpoint_sha256'], 'lock_sha256': core.digest(lock_path),
                               'scorer': lock['scorer']}
    return {'models': model_records, 'recipe_sha256': core.digest(P / 'recipe.json')}, locks, bundles


@torch.inference_mode()
def scores(models, locks, rows, profile, device, workers):
    assert locks[ANCHOR]['scorer'] == 'quadrant_mean'
    parts = {name: [] for name in WEIGHTS}
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    for bundle in core.loader(shared.Views(rows, profile), workers=workers, batch=12):
        grid = bundle.to(device)
        bags = grid[:, quadrants].flatten(0, 1)
        for name, model in models.items():
            main = model(grid).float().softmax(dim=1)[:, 1]
            if locks[name]['scorer'] == 'quadrant_mean':
                region = model(bags).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)
                main = .5 * (main + region.mean(dim=1))
            else:
                assert locks[name]['scorer'] == 'grid16'
            parts[name].extend(main.cpu().tolist())
    parts = {name: np.array(values) for name, values in parts.items()}
    fused = sum(weight * parts[name] for name, weight in WEIGHTS.items())
    assert fused.shape == (len(rows),) and np.isfinite(fused).all()
    return parts[ANCHOR], fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'development', 'evaluate'))
    args = parser.parse_args()
    if args.stage == 'freeze':
        P.mkdir(exist_ok=True)
        shared.create(P / 'recipe.json', recipe())
        return
    assert recipe() == shared.read(P / 'recipe.json')
    plan, locks, bundles = inputs()
    if args.stage == 'development':
        shared.create(P / 'plan.json', plan)
    else:
        assert plan == shared.read(P / 'plan.json')
    torch.set_num_threads(4)
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {name: train.build(ANCHOR).to(device) for name in WEIGHTS}
    for name, model in models.items():
        if name == ANCHOR:
            checkpoint = R66 / 'protocol/average.pt'
        else:
            checkpoint = bundles[name]
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state if name == ANCHOR else state['weights'])
        model.eval()
    blend.P = P
    blend.scores = scores
    if args.stage == 'development':
        blend.development(plan, models, locks, device, 8, False)
    else:
        blend.evaluate(plan, models, locks, device, 8)


if __name__ == '__main__':
    main()
