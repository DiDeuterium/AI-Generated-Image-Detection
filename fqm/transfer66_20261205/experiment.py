"""Replay an average of late from-scratch checkpoints with fresh BN statistics."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R57 = HERE.parent / 'transfer57_20261205'
spec = importlib.util.spec_from_file_location('blend57', R57 / 'experiment.py')
blend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blend)
shared, core = blend.shared, blend.core
train = shared.recent
P = HERE / 'protocol'
ANCHOR = 'wide_codec'
EPOCHS = tuple(range(17, 25))


def inputs():
    plan, locks = blend.inputs()
    base = (train.PROTOCOL / locks[ANCHOR]['checkpoint']).parent
    paths = {epoch: base / f'epoch-{epoch:02d}.pt' for epoch in EPOCHS}
    plan['models'] = {ANCHOR: plan['models'][ANCHOR]}
    plan['moving_average'] = {
        'decay': .75,
        'checkpoints': {str(epoch): core.digest(path) for epoch, path in paths.items()},
        'bn_replay_epoch': 24, 'bn_replay_manifest': core.digest(train.CORE_DIR / 'protocol/manifest.csv'),
    }
    plan.pop('weights')
    plan['code_sha256'] = core.digest(Path(__file__))
    return plan, {ANCHOR: locks[ANCHOR]}, paths


@torch.no_grad()
def average_weights(model, plan, checkpoints, device):
    decay = plan['moving_average']['decay']
    normalizer = sum(decay ** (EPOCHS[-1] - epoch) for epoch in EPOCHS)
    averages = {}
    for epoch, path in checkpoints.items():
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['arm'] == ANCHOR and state['epoch'] == epoch
        weight = decay ** (EPOCHS[-1] - epoch) / normalizer
        for name, tensor in state['weights'].items():
            if tensor.is_floating_point():
                if name not in averages:
                    averages[name] = torch.zeros_like(tensor, dtype=torch.float64)
                averages[name].add_(tensor, alpha=weight)
            else:
                averages[name] = tensor
    model.load_state_dict(averages)
    model.eval()
    for module in model.features.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    rows = core.manifest(train.CORE_DIR / 'protocol')
    assert all(row['path'].startswith('dataset-new/dataset/train/') for row in rows)
    dataset = train.PairedTraining(rows, plan['moving_average']['bn_replay_epoch'], ANCHOR)
    count = 0
    for pixels in core.loader(dataset, workers=8, batch=16):
        pixels = pixels.flatten(0, 1).to(device, non_blocking=True)
        model.features(model.patch_features(pixels).contiguous(memory_format=torch.channels_last))
        count += len(pixels)
    assert count == 6400
    model.eval()
    path = P / 'average.pt'
    with path.open('xb') as stream:
        torch.save(model.state_dict(), stream)
    shared.create(P / 'weights.json', {'sha256': core.digest(path), 'bn_replay_images': count})


@torch.inference_mode()
def scores(models, locks, rows, profile, device, workers):
    assert locks[ANCHOR]['scorer'] == 'quadrant_mean'
    output = {name: [] for name in models}
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    for grid in core.loader(shared.Views(rows, profile), workers=workers, batch=12):
        grid = grid.to(device)
        bags = grid[:, quadrants].flatten(0, 1)
        for name, model in models.items():
            full = model(grid).float().softmax(dim=1)[:, 1]
            groups = model(bags).float().softmax(dim=1)[:, 1].reshape(len(grid), 4)
            output[name].extend((.5 * (full + groups.mean(dim=1))).cpu().tolist())
    anchor, candidate = np.asarray(output[ANCHOR]), np.asarray(output['average'])
    assert candidate.shape == (len(rows),) and np.isfinite(candidate).all()
    return anchor, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'development', 'evaluate'))
    args = parser.parse_args()
    plan, locks, checkpoints = inputs()
    if args.stage == 'freeze':
        P.mkdir(exist_ok=True)
        shared.create(P / 'plan.json', plan)
        return
    assert plan == shared.read(P / 'plan.json')
    torch.set_num_threads(4)
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    anchor = train.load_locked_model(locks[ANCHOR], ANCHOR, device)
    candidate = train.build(ANCHOR).to(device)
    if args.stage == 'development':
        average_weights(candidate, plan, checkpoints, device)
    else:
        assert core.digest(P / 'average.pt') == shared.read(P / 'weights.json')['sha256']
        candidate.load_state_dict(torch.load(P / 'average.pt', map_location=device, weights_only=True))
    candidate.eval()
    models = {ANCHOR: anchor, 'average': candidate}
    blend.P = P
    blend.scores = scores
    if args.stage == 'development':
        blend.development(plan, models, locks, device, 8, False)
    else:
        blend.evaluate(plan, models, locks, device, 8)


if __name__ == '__main__':
    main()
