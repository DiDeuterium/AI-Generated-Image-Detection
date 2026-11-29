"""Compare paired crop augmentation with the original processing at full budget."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
REPLAY_PATH = HERE.parent / 'transfer25_20261128' / 'diagnose.py'
module_spec = importlib.util.spec_from_file_location('crop_diagnosis', REPLAY_PATH)
diagnosis = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(diagnosis)
from experiment import (PixelTexture, PROFILES, calibrate_profiles, initial_parameter_hash,
                        loader, open_rgb, patches, predict, process, parameters,
                        seed_int, select_checkpoint_metrics)

round22 = diagnosis.round22
SOURCE = round22.SOURCE
SOURCE_PROTOCOL = HERE.parent / 'transfer16_20261127' / 'protocol' / 'protocol.json'
DATA_SPLIT = round22.DATA / 'train_val.csv'
PROTOCOL = HERE / 'protocol'
ARMS = ('control', 'canonical_crop')
CROP = {'probability': .25, 'min_side': 336, 'max_side': 480, 'kernel': 'LANCZOS',
        'placement': 'center', 'stage': 'before_original_processing'}
VIEWS = ('native', 'crop_mild', 'crop_strong', 'down_up')
FINGERPRINTS = (Path(__file__), HERE / 'job.sbatch', REPLAY_PATH, SOURCE_PROTOCOL,
                diagnosis.ROUND22 / 'experiment.py',
                SOURCE / 'protocol.json', DATA_SPLIT)


def freeze():
    historical = round22.read_json(SOURCE_PROTOCOL)
    round22.load_source_protocol(SOURCE)
    rows = round22.manifest(SOURCE)
    assert len({r['image_id'] for r in rows}) == 8000
    assert Counter((r['role'], r['label']) for r in rows) == {
        ('train', 0): 3200, ('train', 1): 3200, ('select', 0): 400, ('select', 1): 400,
        ('calibrate', 0): 200, ('calibrate', 1): 200, ('review', 0): 200, ('review', 1): 200,
    }
    for row in rows:
        folder = '0_real' if row['label'] == 0 else '1_fake'
        assert '/' not in row['image_id']
        assert row['path'] == f"dataset-new/dataset/train/{folder}/{row['image_id']}"
    split = {row['image_id']: row['split'] for row in round22.read_csv(DATA_SPLIT)}
    assert set(split) == {row['image_id'] for row in rows}
    assert all(split[row['image_id']] == ('train' if row['role'] == 'train' else 'val')
               for row in rows)
    config = {key: historical[key] for key in (
        'seed', 'epochs', 'batch_images', 'patches_per_image', 'updates_per_epoch', 'amp',
        'lr', 'min_lr', 'weight_decay', 'candidate', 'detail_family', 'stress_profiles',
        'selection', 'calibration', 'augmentation',
    )}
    config.update(arms=list(ARMS), crop=CROP, grid_points=4,
                  selection_and_calibration_profiles=list(PROFILES), review_views=diagnosis.VIEWS,
                  model_spec=historical['backbones']['delayed_stride'], test_accessed=False,
                  fingerprints={str(path.relative_to(round22.REPO)): round22.digest(path)
                                for path in FINGERPRINTS})
    PROTOCOL.mkdir(exist_ok=True)
    round22.create_json(PROTOCOL / 'protocol.json', config)
    print('Frozen protocol', round22.digest(PROTOCOL / 'protocol.json'), flush=True)


def locked_config():
    config = round22.read_json(PROTOCOL / 'protocol.json')
    for name, expected in config['fingerprints'].items():
        assert round22.digest(round22.REPO / name) == expected, name
    round22.load_source_protocol(SOURCE)
    return config


class TrainingPairs(Dataset):
    def __init__(self, rows, epoch, config, arm):
        self.groups = [[r for r in rows if r['role'] == 'train' and r['label'] == label] for label in (0, 1)]
        assert all(len(group) == 3200 for group in self.groups)
        rng = np.random.default_rng(seed_int('order-v1', config['seed'], epoch))
        self.orders = [rng.permutation(3200) for _ in self.groups]
        self.epoch, self.config, self.arm = epoch, config, arm

    def __len__(self):
        return len(self.groups[0])

    def __getitem__(self, index):
        seed = seed_int('train-processing-v1', self.config['seed'], self.epoch, index)
        params = parameters(seed)
        crop = self.config['crop']
        crop_rng = np.random.default_rng(seed_int('canonical-crop-v1', self.config['seed'], self.epoch, index))
        side = 512
        if self.arm == 'canonical_crop' and crop_rng.random() < crop['probability']:
            side = int(crop_rng.integers(crop['min_side'], crop['max_side'] + 1))
        rendered = []
        for group, order in zip(self.groups, self.orders, strict=True):
            image = open_rgb(group[order[index]])
            if side < 512:
                start = (512 - side) // 2
                image = image.crop((start, start, start + side, start + side))
                image = image.resize((512, 512), Image.Resampling.LANCZOS)
            image = process(image, params)
            rendered.append(patches(image, seed=seed_int('crop-v1', self.epoch, index),
                                    count=self.config['patches_per_image']))
        return np.stack(rendered), side < 512


def new_model(config):
    return PixelTexture(normalization='batch', objective=config['candidate'],
                        detail_family=config['detail_family'], backbone='delayed_stride', codec_probe=False)


def original_views(model, rows, config, device, workers):
    return {p: predict(model, rows, p, config, device, workers, grid_points=config['grid_points'])
            for p in PROFILES}


def review_scores(model, rows, config, device, workers):
    scores = {}
    for name, (method, side) in config['review_views'].items():
        dataset = diagnosis.Replay(rows, method, side)
        result = diagnosis.infer(model, device, dataset, workers)
        scores[name] = result['score'].astype(np.float64)
    return scores


def train(arm, workers, smoke):
    config = locked_config()
    assert arm in config['arms']
    run = PROTOCOL / ('smoke' if smoke else 'full') / arm
    run.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    torch.set_num_threads(4)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = new_model(config).to(device)
    initial_hash = sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    assert initial_hash == config['model_spec']['initial_weights_sha256']
    assert initial_parameter_hash(model) == config['model_spec']['initial_parameter_sha256']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    rows = round22.manifest(SOURCE)
    selected = [row for row in rows if row['role'] == 'select']
    signature = round22.digest(PROTOCOL / 'protocol.json')
    print(json.dumps({'arm': arm, 'gpu': torch.cuda.get_device_name(), 'initial_weights_sha256': initial_hash,
                      'protocol_sha256': signature, 'smoke': smoke}), flush=True)
    logs = []
    best_key, best_epoch = (-1., -1.), None
    for epoch in range(1, (1 if smoke else config['epochs']) + 1):
        start = time.monotonic()
        model.train()
        loss_sum, correct, cropped, updates = 0., 0, 0, 0
        pairs = TrainingPairs(rows, epoch, config, arm)
        for inputs, treated in loader(pairs, workers=workers, batch=config['batch_images'] // 2):
            inputs = inputs.flatten(0, 1).to(device, non_blocking=True)
            assert inputs.shape[1] == config['patches_per_image']
            labels = torch.tensor([0, 1], device=device).repeat(len(inputs) // 2)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            cropped += int(treated.sum())
            loss_sum += float(loss.detach())
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            if smoke and updates == 6:
                break
        assert updates == (6 if smoke else config['updates_per_epoch'])
        assert (cropped > 0) == (arm == 'canonical_crop')
        lr = schedule.get_last_lr()[0]
        schedule.step()
        checkpoint = run / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': schedule.state_dict(), 'epoch': epoch, 'arm': arm,
                    'protocol_sha256': signature, 'initial_weights_sha256': initial_hash,
                    'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state()}, temp)
        temp.replace(checkpoint)

        if smoke:
            before = review_scores(model, selected[:16], config, device, workers)
            restored = new_model(config).to(device)
            restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['weights'])
            after = review_scores(restored, selected[:16], config, device, workers)
            for name in VIEWS:
                np.testing.assert_array_equal(before[name], after[name])
            original = original_views(restored, selected[:16], config, device, workers)
            np.testing.assert_array_equal(after['native'], original['native'])
            print(f'GPU smoke passed for {arm}; {cropped} cropped training pairs', flush=True)
            return

        scores = original_views(model, selected, config, device, workers)
        aucs, key = select_checkpoint_metrics(selected, scores)
        if key > best_key:
            best_key, best_epoch = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'lr': lr, 'cropped_pairs': cropped,
                 'cropped_fraction': cropped / len(pairs), 'train_loss': loss_sum / updates,
                 'train_accuracy': correct / (updates * config['batch_images']),
                 'selection_aurocs': aucs, 'best_epoch_so_far': best_epoch,
                 'seconds': time.monotonic() - start}
        logs.append(entry)
        round22.write_json(run / 'epochs.json', logs)
        print(json.dumps(entry), flush=True)

    chosen = run / f'epoch-{best_epoch:02d}.pt'
    model.load_state_dict(torch.load(chosen, map_location=device, weights_only=True)['weights'])
    calibration = [row for row in rows if row['role'] == 'calibrate']
    cal_scores = original_views(model, calibration, config, device, workers)
    thresholds, objective = calibrate_profiles([row['label'] for row in calibration], cal_scores)
    lock = {'arm': arm, 'epoch': best_epoch, 'checkpoint_sha256': round22.digest(chosen),
            'protocol_sha256': signature, 'initial_weights_sha256': initial_hash,
            'thresholds': thresholds, 'calibration_objective': objective,
            'test_accessed': False}
    round22.create_json(run / 'lock.json', lock)
    review = [row for row in rows if row['role'] == 'review']
    scores = review_scores(model, review, config, device, workers)
    round22.write_csv(run / 'review_scores.csv', [
        dict(image_id=row['image_id'], label=row['label'], source=row['source'],
             **{name: float(scores[name][i]) for name in VIEWS})
        for i, row in enumerate(review)
    ])
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock}), flush=True)


def compare():
    locked_config()
    report = {'test_accessed': False, 'roles': {'review': 400}, 'arms': {}, 'paired': {}}
    scores, thresholds = {}, {}
    label_rows = [(row['image_id'], row['label'], row['source'])
                  for row in round22.manifest(SOURCE) if row['role'] == 'review']
    labels = np.array([label for _, label, _ in label_rows])
    sources = np.array([source for _, _, source in label_rows])
    for arm in ARMS:
        run = PROTOCOL / 'full' / arm
        lock = round22.read_json(run / 'lock.json')
        histories = round22.read_json(run / 'epochs.json')
        config = locked_config()
        assert len(histories) == config['epochs']
        assert all(row['updates'] == config['updates_per_epoch'] for row in histories)
        assert lock['protocol_sha256'] == round22.digest(PROTOCOL / 'protocol.json')
        assert lock['checkpoint_sha256'] == round22.digest(run / f"epoch-{lock['epoch']:02d}.pt")
        assert lock['test_accessed'] is False
        rows = round22.read_csv(run / 'review_scores.csv')
        assert [(row['image_id'], int(row['label']), row['source']) for row in rows] == label_rows
        thresholds[arm] = lock['thresholds']['primary']
        scores[arm] = {name: np.array([float(row[name]) for row in rows]) for name in VIEWS}
        report['arms'][arm] = {
            'epoch': lock['epoch'], 'threshold': thresholds[arm],
            'views': {name: diagnosis.summarize(labels, sources, values, thresholds[arm])
                      for name, values in scores[arm].items()},
        }
    for name in VIEWS:
        report['paired'][name] = diagnosis.paired_difference(
            labels, scores['control'][name] - thresholds['control'],
            scores['canonical_crop'][name] - thresholds['canonical_crop'], 0.)
    round22.create_json(PROTOCOL / 'comparison.json', report)
    for name in VIEWS:
        print(name, json.dumps(report['paired'][name]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'train', 'compare'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    elif args.command == 'train':
        if args.arm is None:
            parser.error('train requires --arm')
        train(args.arm, args.workers, args.smoke)
    else:
        compare()


if __name__ == '__main__':
    main()
