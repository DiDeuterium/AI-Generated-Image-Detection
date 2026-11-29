"""Replace the patch encoder while preserving the round 22 image protocol and readout."""
import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROUND16 = HERE.parent / 'transfer16_20261127'
ROUND22 = HERE.parent / 'transfer22_20261128'
ROUND28 = HERE.parent / 'transfer28_20261128'
PROTOCOL = HERE / 'protocol'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load_module('round22', ROUND22 / 'experiment.py')
baseline = load_module('round16_experiment', ROUND16 / 'experiment.py')
readout = load_module('round16_model', ROUND16 / 'model.py')
clip = load_module('openai_clip_model', ROUND28 / 'upstream/clip_model.py')
from experiment import Evaluation, loader, predict, select_checkpoint_metrics

ARCHIVE = ROUND28 / 'weights/ViT-L-14.pt'
ARCHIVE_SHA256 = 'b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'
BASELINE_PROTOCOL = ROUND16 / 'protocol/protocol.json'
BASELINE_GRID_LOCK = ROUND22 / 'protocol/lock.json'
TAIL_LR = 5e-6


class ClipPatchEncoder(nn.Module):
    """Convert raw 128 px patch tokens to the original CNN head's 64-channel interface."""
    def __init__(self):
        super().__init__()
        visual = clip.VisionTransformer(224, 14, 1024, 24, 16, 768)
        archive = torch.jit.load(str(ARCHIVE), map_location='cpu')
        visual.load_state_dict({name.removeprefix('visual.'): tensor
                                for name, tensor in archive.state_dict().items()
                                if name.startswith('visual.')})
        visual.requires_grad_(False)
        visual.transformer.resblocks[-2:].requires_grad_(True)
        visual.ln_post.requires_grad_(True)
        self.visual = visual
        # Change only the position table. The RGB crop itself stays at native scale.
        position_grid = visual.positional_embedding.detach()[1:].T.reshape(1, 1024, 16, 16)
        positions = F.interpolate(position_grid, size=(9, 9), mode='bicubic', align_corners=False)
        position_table = torch.cat((visual.positional_embedding.detach()[:1], positions.flatten(2)[0].T))
        self.register_buffer('positions', position_table, persistent=False)
        self.register_buffer('mean', torch.tensor((.48145466, .4578275, .40821073)).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('std', torch.tensor((.26862954, .26130258, .27577711)).view(1, 3, 1, 1),
                             persistent=False)
        self.channel_projection = nn.Conv2d(1024, 64, 1, bias=False)

    def forward(self, patches):
        visual = self.visual
        pixels = (patches.float().div(255.) - self.mean) / self.std
        mapped = visual.conv1(pixels)
        height, width = mapped.shape[-2:]
        assert (height, width) == (9, 9)
        tokens = mapped.flatten(2).transpose(1, 2)
        cls = visual.class_embedding.expand(tokens.shape[0], 1, -1)
        tokens = visual.ln_pre(torch.cat((cls, tokens), dim=1) + self.positions)
        tokens = visual.transformer(tokens.transpose(0, 1)).transpose(0, 1)
        patch_tokens = visual.ln_post(tokens[:, 1:])
        feature_map = patch_tokens.transpose(1, 2).reshape(len(tokens), -1, height, width)
        return self.channel_projection(feature_map.contiguous())


class Detector(readout.PixelTexture):
    def __init__(self):
        super().__init__(normalization='batch', objective='patch_evidence',
                         detail_family='chroma', backbone='delayed_stride')
        # Keep the original statistics, attention, classifier and evidence path.
        del self.high_pass
        self.features = nn.ModuleList([ClipPatchEncoder()])
        self.codec_probe = False

    def patch_features(self, views):
        return views.flatten(0, 1)


def plan_inputs():
    r22, cfg, model_lock = core.load_config(ROUND22 / 'protocol')
    original = core.read_json(BASELINE_PROTOCOL)
    grid_lock = core.read_json(BASELINE_GRID_LOCK)
    assert grid_lock['protocol_sha256'] == core.digest(ROUND22 / 'protocol/protocol.json')
    assert grid_lock['checkpoint_sha256'] == r22['checkpoint_sha256'] == model_lock['checkpoint_sha256']
    assert grid_lock['locked_areas']['grid16']['grid_points'] == 4
    rows = core.manifest(core.SOURCE)
    assert len({row['image_id'] for row in rows}) == 8000
    assert Counter((row['role'], row['label']) for row in rows) == {
        ('train', 0): 3200, ('train', 1): 3200, ('select', 0): 400, ('select', 1): 400,
        ('calibrate', 0): 200, ('calibrate', 1): 200, ('review', 0): 200, ('review', 1): 200,
    }
    csv_path = core.DATA / 'train_val.csv'
    fixed = {row['image_id']: (row['split'], int(row['label'])) for row in core.read_csv(csv_path)}
    assert set(fixed) == {row['image_id'] for row in rows}
    for row in rows:
        assert fixed[row['image_id']] == ('train' if row['role'] == 'train' else 'val', row['label'])
        folder = '0_real' if row['label'] == 0 else '1_fake'
        assert '/' not in row['image_id']
        assert row['path'] == f"dataset-new/dataset/train/{folder}/{row['image_id']}"
    assert original['data_sha256'] == cfg['data_sha256']
    assert core.digest(ARCHIVE) == ARCHIVE_SHA256
    paths = (Path(__file__), HERE / 'job.sbatch', BASELINE_PROTOCOL, BASELINE_GRID_LOCK,
             ROUND16 / 'experiment.py', ROUND16 / 'model.py', ROUND28 / 'upstream/clip_model.py',
             core.SOURCE / 'protocol.json', csv_path)
    for name in ('experiment.py', 'model.py'):
        assert core.digest(ROUND16 / name) == original['code_sha256'][name]
    for name in ('grid_statistics.py', 'texture_statistics.py'):
        assert core.digest(core.SOURCE.parent / name) == original['code_sha256'][name]
    settings = {key: original[key] for key in (
        'epochs', 'batch_images', 'patches_per_image', 'patch_side', 'updates_per_epoch',
        'lr', 'min_lr', 'weight_decay', 'amp', 'seed', 'stress_profiles', 'augmentation',
        'selection', 'calibration',
    )}
    assert settings['amp'] is False
    plan = {'settings': settings, 'base_sha256': ARCHIVE_SHA256,
            'profiles': list(core.PROFILES), 'grid_points': r22['grid_points'],
            'checkpoint_selection_grid': 3, 'calibration_review_test_grid': 4,
            'clip_tail_lr': TAIL_LR, 'tail_layers': 2, 'gradient_clip': 5.,
            'baseline_threshold': grid_lock['locked_areas']['grid16']['thresholds']['primary'],
            'files': {str(path.relative_to(core.REPO)): core.digest(path) for path in paths},
            'test_accessed': False}
    return plan, rows


def weights(model):
    return {name: parameter.detach().cpu() for name, parameter in model.named_parameters()
            if parameter.requires_grad}


def restore(model, path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    assert state['plan_sha256'] == core.digest(PROTOCOL / 'plan.json')
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert set(state['trainable']) == expected
    missing, unexpected = model.load_state_dict(state['trainable'], strict=False)
    assert not unexpected and set(missing) == set(model.state_dict()) - expected
    return state['epoch']


def assert_same_readout(model):
    torch.manual_seed(42)
    original = readout.PixelTexture(normalization='batch', objective='patch_evidence',
                                    detail_family='chroma', backbone='delayed_stride')
    for name, parameter in original.named_parameters():
        if name == 'high_pass' or name.startswith('features.'):
            continue
        assert torch.equal(parameter, model.get_parameter(name).detach().cpu()), name


def predict_profiles(model, rows, config, device, workers, grid):
    return {profile: predict(model, rows, profile, config, device, workers, grid_points=grid)
            for profile in core.PROFILES}


def train(plan, rows, device, workers, smoke):
    config = plan['settings']
    subsets = {role: [row for row in rows if row['role'] == role]
               for role in ('select', 'calibrate', 'review')}
    root = PROTOCOL / ('smoke' if smoke else 'full')
    root.mkdir(exist_ok=False)
    model = Detector().to(device)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    tail = [p for name, p in trainable if name.startswith('features.0.visual.')]
    head = [p for name, p in trainable if not name.startswith('features.0.visual.')]
    optimizer = torch.optim.AdamW([{'params': head, 'lr': config['lr']},
                                   {'params': tail, 'lr': plan['clip_tail_lr']}],
                                  weight_decay=config['weight_decay'])
    min_fraction = config['min_lr'] / config['lr']

    def rate(epoch):
        return min_fraction + (1. - min_fraction) * (1 + math.cos(math.pi * epoch / config['epochs'])) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    signature = core.digest(PROTOCOL / 'plan.json')
    tracked = model.features[0].visual.transformer.resblocks[-1].ln_2.weight
    if smoke:
        assert_same_readout(model)
        initial_tail = tracked.detach().clone()
        selected = subsets['select'][:16]
        for profile in core.PROFILES:
            new = Evaluation(selected, profile, config, grid_points=3)
            old = baseline.Evaluation(selected, profile, config)
            for index in (0, 7, 15):
                np.testing.assert_array_equal(new[index], old[index])
    best, best_epoch, logs = (-1., -1.), None, []
    print(json.dumps({'stage': 'train_start', 'gpu': torch.cuda.get_device_name(),
                      'plan_sha256': signature, 'smoke': smoke}), flush=True)
    for epoch in range(1, (1 if smoke else config['epochs']) + 1):
        started = time.monotonic()
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        total_loss, correct, updates = 0., 0, 0
        dataset = baseline.PairedTraining(rows, epoch, config)
        for pairs in loader(dataset, workers=workers, batch=config['batch_images'] // 2):
            views = pairs.flatten(0, 1).to(device, non_blocking=True)
            assert views.shape[1:] == (4, 3, 128, 128)
            labels = torch.tensor([0, 1], device=device).repeat(len(pairs))
            optimizer.zero_grad(set_to_none=True)
            logits = model(views)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], plan['gradient_clip'],
                                           error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach())
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            updates += 1
            if smoke and updates == 3:
                break
        training_seconds = time.monotonic() - started
        assert updates == (3 if smoke else config['updates_per_epoch'])
        rates = schedule.get_last_lr()
        schedule.step()
        checkpoint = root / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'trainable': weights(model), 'epoch': epoch, 'plan_sha256': signature}, temp)
        temp.replace(checkpoint)
        if smoke:
            assert not torch.equal(tracked, initial_tail)
            assert model.features[0].visual.conv1.weight.grad is None
            restored = Detector().to(device)
            assert restore(restored, checkpoint, device) == epoch
            for grid in (3, 4):
                examples = subsets['select'][:8]
                scores = predict_profiles(model, examples, config, device, workers, grid)
                reloaded = predict_profiles(restored, examples, config, device, workers, grid)
                for profile in scores:
                    np.testing.assert_array_equal(scores[profile], reloaded[profile])
            print(json.dumps({'stage': 'gpu_smoke_passed', 'three_updates_seconds': training_seconds,
                              'cuda_peak_bytes': torch.cuda.max_memory_allocated(device),
                              'training_patches': 4, 'selection_patches': 9, 'test_patches': 16}),
                  flush=True)
            return

        print(json.dumps({'stage': 'training_complete_for_epoch', 'epoch': epoch, 'updates': updates,
                          'seconds': training_seconds}), flush=True)
        selected = subsets['select']
        scores = predict_profiles(model, selected, config, device, workers, plan['checkpoint_selection_grid'])
        aucs, key = select_checkpoint_metrics(selected, scores)
        if key > best:
            best, best_epoch = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'rates': rates, 'selection_aurocs': aucs,
                 'best_epoch_so_far': best_epoch, 'train_loss': total_loss / updates,
                 'train_accuracy': correct / (updates * config['batch_images']),
                 'seconds': time.monotonic() - started}
        logs.append(entry)
        core.write_json(root / 'epochs.json', logs)
        print(json.dumps(entry), flush=True)

    chosen = root / f'epoch-{best_epoch:02d}.pt'
    assert restore(model, chosen, device) == best_epoch
    calibration = subsets['calibrate']
    grid = plan['calibration_review_test_grid']
    scores = predict_profiles(model, calibration, config, device, workers, grid)
    thresholds, objective = core.calibrate_profiles([r['label'] for r in calibration], scores)
    lock = {'epoch': best_epoch, 'checkpoint_sha256': core.digest(chosen), 'plan_sha256': signature,
            'calibration_objective': objective, 'thresholds': thresholds, 'grid_points': grid,
            'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    review = subsets['review']
    scores = predict_profiles(model, review, config, device, workers, grid)
    report = {p: core.measure([r['label'] for r in review], score, thresholds)
              for p, score in scores.items()}
    core.create_json(PROTOCOL / 'review.json', report)
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock, 'native': report['native']['primary']}),
          flush=True)


def evaluate(plan, device, workers):
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == core.digest(PROTOCOL / 'plan.json')
    assert lock['test_accessed'] is False and (PROTOCOL / 'review.json').is_file()
    assert lock['grid_points'] == plan['calibration_review_test_grid']
    checkpoint = PROTOCOL / 'full' / f"epoch-{lock['epoch']:02d}.pt"
    assert core.digest(checkpoint) == lock['checkpoint_sha256']
    model = Detector().to(device)
    assert restore(model, checkpoint, device) == lock['epoch']
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    ref_path = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref_path) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref_path)
    ids = [row['image_id'] for row in reference]
    assert len(ids) == len(set(ids)) == 1000 and all('/' not in item for item in ids)
    assert ids == [row['image_id'] for row in core.read_csv(template)]
    assert Counter(row['label'] for row in reference) == {'0': 500, '1': 500}
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in reference]
    labels = np.array([r['label'] for r in rows])
    scores = predict(model, rows, 'native', plan['settings'], device, workers,
                     grid_points=lock['grid_points'])
    predictions = scores >= lock['thresholds']['primary']
    correct = int((predictions == labels).sum())
    report = {'epoch': lock['epoch'], 'reference_is_offline_not_official_ground_truth': True,
              'thresholds': lock['thresholds'], 'correct': correct,
              'images_short_of_80': max(0, 800 - correct),
              'metrics': core.measure(labels, scores, lock['thresholds'])}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], score=float(s), prediction=int(p))
        for row, s, p in zip(rows, scores, predictions, strict=True)
    ])
    core.create_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    plan, rows = plan_inputs()
    if args.stage == 'freeze':
        PROTOCOL.mkdir(exist_ok=True)
        core.create_json(PROTOCOL / 'plan.json', plan)
        print('Frozen plan', core.digest(PROTOCOL / 'plan.json'), flush=True)
        return
    assert plan == core.read_json(PROTOCOL / 'plan.json')
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = plan['settings']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if args.stage == 'evaluate':
        evaluate(plan, device, args.workers)
    else:
        train(plan, rows, device, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
