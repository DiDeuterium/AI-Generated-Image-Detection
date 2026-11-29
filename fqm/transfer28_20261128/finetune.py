"""Fine-tune the last two blocks of the official CLIP ViT-L/14 vision encoder."""
import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from upstream.clip_model import VisionTransformer

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'round22', HERE.parent / 'transfer22_20261128' / 'experiment.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from experiment import loader, open_rgb, parameters, process, seed_int, select_checkpoint_metrics

PROTOCOL = HERE / 'protocol'
ARCHIVE = HERE / 'weights' / 'ViT-L-14.pt'
ARCHIVE_SHA256 = 'b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'
ARCHIVE_URL = f'https://openaipublic.azureedge.net/clip/models/{ARCHIVE_SHA256}/ViT-L-14.pt'
VIEW_SIDE = 224
MEAN = (.48145466, .4578275, .40821073)
STD = (.26862954, .26130258, .27577711)
SEED = 42
EPOCHS = 10
BATCH_IMAGES = 32
FILES = ('finetune.py', 'job.sbatch', 'upstream/clip_model.py', 'upstream/revision.txt')


def freeze():
    config = core.load_source_protocol(core.SOURCE)
    rows = core.manifest(core.SOURCE)
    assert len({r['image_id'] for r in rows}) == 8000
    assert Counter((r['role'], r['label']) for r in rows) == {
        ('train', 0): 3200, ('train', 1): 3200, ('select', 0): 400, ('select', 1): 400,
        ('calibrate', 0): 200, ('calibrate', 1): 200, ('review', 0): 200, ('review', 1): 200,
    }
    for row in rows:
        directory = '0_real' if row['label'] == 0 else '1_fake'
        assert '/' not in row['image_id']
        assert row['path'] == f"dataset-new/dataset/train/{directory}/{row['image_id']}"
    csv_path = core.DATA / 'train_val.csv'
    fixed = {r['image_id']: (r['split'], int(r['label'])) for r in core.read_csv(csv_path)}
    assert set(fixed) == {row['image_id'] for row in rows}
    assert all(fixed[r['image_id']] == ('train' if r['role'] == 'train' else 'val', r['label'])
               for r in rows)
    assert core.digest(ARCHIVE) == ARCHIVE_SHA256
    plan = {
        'architecture': 'OpenAI CLIP ViT-L/14 visual encoder',
        'weights_url': ARCHIVE_URL, 'weights_sha256': ARCHIVE_SHA256,
        'source_protocol_sha256': core.digest(core.SOURCE / 'protocol.json'),
        'manifest_sha256': config['data_sha256'], 'train_val_sha256': core.digest(csv_path),
        'code_sha256': {filename: core.digest(HERE / filename) for filename in FILES},
        'seed': SEED, 'epochs': EPOCHS, 'batch_images': BATCH_IMAGES, 'updates_per_epoch': 200,
        'normalization': {'mean': MEAN, 'std': STD}, 'clip_input_side': VIEW_SIDE,
        'train_views': 'Bicubic whole image and one random native 224 crop',
        'eval_views': 'Bicubic whole image and four native 224 corner crops',
        'pooling': 'Equal-weight whole and local pooled L2-normalized projected CLIP features',
        'unfrozen': ['visual.transformer.resblocks.22', 'visual.transformer.resblocks.23',
                     'visual.ln_post', 'head'],
        'lr': {'encoder_tail': 5e-6, 'head': 5e-4}, 'weight_decay': .01,
        'schedule': 'linear warmup over one epoch then cosine to 10 percent',
        'precision': 'BF16 autocast', 'profiles': list(core.PROFILES),
        'selection': config['selection'], 'calibration': config['calibration'],
        'test_accessed': False,
    }
    PROTOCOL.mkdir(exist_ok=True)
    core.create_json(PROTOCOL / 'plan.json', plan)
    print('Frozen plan', core.digest(PROTOCOL / 'plan.json'), flush=True)


def locked_config():
    plan = core.read_json(PROTOCOL / 'plan.json')
    assert plan['source_protocol_sha256'] == core.digest(core.SOURCE / 'protocol.json')
    assert plan['train_val_sha256'] == core.digest(core.DATA / 'train_val.csv')
    for filename, expected in plan['code_sha256'].items():
        assert core.digest(HERE / filename) == expected, filename
    assert core.digest(ARCHIVE) == plan['weights_sha256'] == ARCHIVE_SHA256
    return plan, core.load_source_protocol(core.SOURCE)


def make_views(image, crop_rng=None):
    width, height = image.size
    assert min(width, height) >= VIEW_SIDE
    right, bottom = width - VIEW_SIDE, height - VIEW_SIDE
    whole = image.resize((VIEW_SIDE, VIEW_SIDE), Image.Resampling.BICUBIC)
    if crop_rng is None:
        coords = ((0, 0), (right, 0), (0, bottom), (right, bottom))
    else:
        coords = ((int(crop_rng.integers(right + 1)), int(crop_rng.integers(bottom + 1))),)
    crops = [image.crop((x, y, x + VIEW_SIDE, y + VIEW_SIDE)) for x, y in coords]
    return np.stack([np.asarray(view).transpose(2, 0, 1) for view in [whole, *crops]])


class TrainPairs(Dataset):
    def __init__(self, rows, epoch):
        self.groups = [[row for row in rows if row['role'] == 'train' and row['label'] == label]
                       for label in (0, 1)]
        assert all(len(group) == 3200 for group in self.groups)
        rng = np.random.default_rng(seed_int('order-v1', SEED, epoch))
        self.orders = [rng.permutation(len(group)) for group in self.groups]
        self.epoch = epoch

    def __len__(self):
        return len(self.groups[0])

    def __getitem__(self, index):
        params = parameters(seed_int('train-processing-v1', SEED, self.epoch, index))
        crop_seed = seed_int('clip-crop-v1', SEED, self.epoch, index)
        images = [process(open_rgb(group[order[index]]), params)
                  for group, order in zip(self.groups, self.orders, strict=True)]
        return np.stack([make_views(image, np.random.default_rng(crop_seed)) for image in images])


class Evaluation(Dataset):
    def __init__(self, rows, profile, config):
        self.rows, self.profile, self.config = rows, profile, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = open_rgb(self.rows[index])
        if self.profile != 'native':
            image = process(image, self.config['stress_profiles'][self.profile])
        return make_views(image)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer(224, 14, 1024, 24, 16, 768)
        archive = torch.jit.load(str(ARCHIVE), map_location='cpu')
        state = {name.removeprefix('visual.'): value for name, value in archive.state_dict().items()
                 if name.startswith('visual.')}
        self.visual.load_state_dict(state, strict=True)
        self.visual.requires_grad_(False)
        self.visual.transformer.resblocks[-2:].requires_grad_(True)
        self.visual.ln_post.requires_grad_(True)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 2))
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images):
        pixels = (images.flatten(0, 1).float().div(255.) - self.mean) / self.std
        features = F.normalize(self.visual(pixels).float(), dim=-1).unflatten(0, images.shape[:2])
        pooled = .5 * (features[:, 0] + features[:, 1:].mean(dim=1))
        return self.head(pooled)


def trained_weights(model):
    return {name: parameter.detach().cpu() for name, parameter in model.named_parameters()
            if parameter.requires_grad}


def restore(model, checkpoint, device, signature):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state['plan_sha256'] == signature
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert set(state['trained']) == expected
    missing, unexpected = model.load_state_dict(state['trained'], strict=False)
    assert not unexpected and set(missing) == set(model.state_dict()) - expected
    return state['epoch']


@torch.inference_mode()
def score(model, rows, profile, config, device, workers):
    model.eval()
    scores = []
    dataset = Evaluation(rows, profile, config)
    for images in loader(dataset, workers=workers, batch=8):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(images.to(device, non_blocking=True))
        probabilities = logits.float().softmax(dim=1)[:, 1]
        assert torch.isfinite(probabilities).all()
        scores.extend(probabilities.cpu().tolist())
    return np.asarray(scores)


def train(plan, config, device, workers, smoke):
    rows = core.manifest(core.SOURCE)
    subsets = {role: [r for r in rows if r['role'] == role] for role in ('select', 'calibrate', 'review')}
    root = PROTOCOL / ('smoke' if smoke else 'full')
    root.mkdir(exist_ok=False)
    model = Detector().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    encoder = [p for p in model.visual.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': encoder, 'lr': plan['lr']['encoder_tail']},
         {'params': model.head.parameters(), 'lr': plan['lr']['head']}],
        weight_decay=plan['weight_decay'])
    nsteps = plan['updates_per_epoch']

    def multiplier(update):
        if update < nsteps:
            return (update + 1) / nsteps
        progress = (update - nsteps) / ((plan['epochs'] - 1) * nsteps)
        return .1 + .45 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    signature = core.digest(PROTOCOL / 'plan.json')
    metric_log = []
    best_key, best_epoch = (-1., -1.), None
    tracked = model.visual.transformer.resblocks[-1].ln_2.weight
    original = tracked.detach().clone() if smoke else None
    for epoch in range(1, (1 if smoke else plan['epochs']) + 1):
        started = time.monotonic()
        model.train()
        total_loss, correct, updates = 0., 0, 0
        dataset = TrainPairs(rows, epoch)
        torch.cuda.reset_peak_memory_stats(device)
        for pairs in loader(dataset, workers=workers, batch=BATCH_IMAGES // 2):
            images = pairs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0, 1], device=device).repeat(len(pairs))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total_loss += float(loss.detach())
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            updates += 1
            if smoke and updates == 3:
                break
        assert updates == (3 if smoke else nsteps)
        checkpoint = root / f'epoch-{epoch:02d}.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'trained': trained_weights(model), 'epoch': epoch, 'plan_sha256': signature}, temp)
        temp.replace(checkpoint)
        if smoke:
            assert not torch.equal(tracked, original), 'Vision encoder tail did not update'
            assert model.visual.conv1.weight.grad is None
            examples = subsets['select'][:8]
            first = {p: score(model, examples, p, config, device, workers) for p in core.PROFILES}
            restored = Detector().to(device)
            assert restore(restored, checkpoint, device, signature) == epoch
            for profile, expected in first.items():
                np.testing.assert_array_equal(score(restored, examples, profile, config, device, workers),
                                              expected)
            print(json.dumps({'stage': 'gpu_smoke_passed', 'gpu': torch.cuda.get_device_name(),
                              'cuda_peak_bytes': torch.cuda.max_memory_allocated(device),
                              'elapsed_seconds': time.monotonic() - started,
                              'trainable_parameters': sum(p.numel() for p in trainable)}), flush=True)
            return

        print(json.dumps({'stage': 'epoch_training_complete', 'epoch': epoch, 'updates': updates,
                          'seconds': time.monotonic() - started}), flush=True)
        selected = subsets['select']
        scores = {p: score(model, selected, p, config, device, workers) for p in core.PROFILES}
        aucs, key = select_checkpoint_metrics(selected, scores)
        if key > best_key:
            best_key, best_epoch = key, epoch
        entry = {'epoch': epoch, 'updates': updates, 'train_loss': total_loss / updates,
                 'train_accuracy': correct / (updates * BATCH_IMAGES),
                 'selection_aurocs': aucs, 'best_epoch_so_far': best_epoch,
                 'cuda_peak_bytes': torch.cuda.max_memory_allocated(device),
                 'seconds': time.monotonic() - started}
        metric_log.append(entry)
        core.write_json(root / 'epochs.json', metric_log)
        print(json.dumps(entry), flush=True)

    checkpoint = root / f'epoch-{best_epoch:02d}.pt'
    assert restore(model, checkpoint, device, signature) == best_epoch
    calibration = subsets['calibrate']
    scores = {p: score(model, calibration, p, config, device, workers) for p in core.PROFILES}
    thresholds, objective = core.calibrate_profiles([r['label'] for r in calibration], scores)
    lock = {'epoch': best_epoch, 'plan_sha256': signature, 'checkpoint_sha256': core.digest(checkpoint),
            'base_sha256': ARCHIVE_SHA256, 'thresholds': thresholds,
            'calibration_objective': objective, 'test_accessed': False}
    core.create_json(PROTOCOL / 'lock.json', lock)
    review = subsets['review']
    report = {p: core.measure([r['label'] for r in review],
                              score(model, review, p, config, device, workers), thresholds)
              for p in core.PROFILES}
    core.create_json(PROTOCOL / 'review.json', report)
    print(json.dumps({'stage': 'locked_and_reviewed', 'lock': lock, 'native': report['native']['primary']}),
          flush=True)


def evaluate(config, device, workers):
    signature = core.digest(PROTOCOL / 'plan.json')
    lock_path = PROTOCOL / 'lock.json'
    lock = core.read_json(lock_path)
    assert lock['plan_sha256'] == signature and lock['base_sha256'] == ARCHIVE_SHA256
    assert lock['test_accessed'] is False and (PROTOCOL / 'review.json').is_file()
    checkpoint = PROTOCOL / 'full' / f"epoch-{lock['epoch']:02d}.pt"
    assert lock['checkpoint_sha256'] == core.digest(checkpoint)
    model = Detector().to(device)
    assert restore(model, checkpoint, device, signature) == lock['epoch']
    core.create_json(PROTOCOL / 'test_evaluation_started.json', {'lock_sha256': core.digest(lock_path)})
    checks = core.read_json(core.SOURCE / 'data_checks.json')['reference_check']
    ref_path = core.REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    template = core.DATA / 'sample_submission.csv'
    assert core.digest(ref_path) == checks['reference_sha256']
    assert core.digest(template) == checks['template_sha256']
    reference = core.read_csv(ref_path)
    ids = [r['image_id'] for r in reference]
    assert len(ids) == len(set(ids)) == 1000
    assert ids == [r['image_id'] for r in core.read_csv(template)]
    assert Counter(r['label'] for r in reference) == {'0': 500, '1': 500}
    assert all('/' not in image_id for image_id in ids)
    rows = [dict(image_id=r['image_id'], path=f"dataset-new/dataset/test/{r['image_id']}",
                 label=int(r['label'])) for r in reference]
    labels = np.array([r['label'] for r in rows])
    scores = score(model, rows, 'native', config, device, workers)
    metrics = core.measure(labels, scores, lock['thresholds'])
    predictions = scores >= lock['thresholds']['primary']
    correct = int((predictions == labels).sum())
    report = {'epoch': lock['epoch'], 'reference_is_offline_not_official_ground_truth': True,
              'thresholds': lock['thresholds'], 'correct': correct,
              'images_short_of_80': max(0, 800 - correct), 'metrics': metrics}
    core.write_csv(PROTOCOL / 'test_scores.csv', [
        dict(image_id=r['image_id'], label=r['label'], score=float(s), prediction=int(p))
        for r, s, p in zip(rows, scores, predictions, strict=True)])
    core.create_json(PROTOCOL / 'test_results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze()
        return
    plan, config = locked_config()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.stage == 'evaluate':
        evaluate(config, device, args.workers)
    else:
        train(plan, config, device, args.workers, args.stage == 'smoke')


if __name__ == '__main__':
    main()
