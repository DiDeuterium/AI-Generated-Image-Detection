"""Build content-matched training pairs without mixing the validation roles."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from experiment import HERE, digest, manifest, open_rgb


def descriptors(row):
    thumbnail = np.asarray(open_rgb(row).resize((4, 4), Image.Resampling.BOX), dtype=np.float32) / 255
    mean = thumbnail.mean(axis=(0, 1))
    return mean, (thumbnail - mean).ravel()


def normalized_family(values):
    return (values - values.mean(axis=0)) / values.std(axis=0).clip(.04) / np.sqrt(values.shape[1])


def match_by_pools(distances, rng, pools):
    real_order, fake_order = (rng.permutation(len(distances)) for _ in (0, 1))
    matching = np.empty(len(distances), dtype=np.int64)
    for real, fake in zip(np.split(real_order, pools), np.split(fake_order, pools), strict=True):
        left, right = linear_sum_assignment(distances[np.ix_(real, fake)])
        matching[real[left]] = fake[right]
    return matching


def summary(costs):
    return {name: float(v) for name, v in zip(('mean', 'median', 'p90'),
                                           (np.mean(costs), np.median(costs), np.quantile(costs, .90)))}


def main():
    protocol = HERE / 'protocol'
    rows = manifest(protocol)
    groups = [[r for r in rows if r['role'] == 'train' and r['label'] == label] for label in (0, 1)]
    assert len(groups[0]) == len(groups[1]) == 3200
    with ThreadPoolExecutor(max_workers=8) as pool:
        averages, layouts = map(np.stack, zip(*pool.map(descriptors, groups[0] + groups[1])))
    values = [normalized_family(family) for family in (averages, layouts)]
    features = np.concatenate(values, axis=1)
    cost = cdist(features[:3200], features[3200:], metric='sqeuclidean')
    rng = np.random.default_rng(2542026)
    schedules = np.stack([match_by_pools(cost, rng, 4) for _ in range(4)])
    assert np.all(np.sort(schedules, axis=1) == np.arange(3200))
    rows = np.arange(3200)
    results = {
        'training_only': True,
        'train_images': 6400,
        'manifest_sha256': digest(protocol / 'manifest.csv'),
        'descriptor': 'equal family-scaled 4x4 RGB BOX thumbnail channel mean and centered coarse layout',
        'seed': 2542026,
        'independent_random_pools_per_schedule': 4,
        'schedules': len(schedules),
        'random_pairing_distances': summary(np.stack([cost[rows, rng.permutation(len(rows))] for _ in schedules])),
        'matched_pairing_distances': summary(cost[rows[None, :], schedules]),
        'mean_distinct_partners_per_real': float(np.mean([len(set(partners)) for partners in schedules.T])),
    }
    with (protocol / 'pair_schedule.npy').open('xb') as stream:
        np.save(stream, schedules, allow_pickle=False)
    with (protocol / 'pairing_audit.json').open('x') as stream:
        json.dump(results, stream, indent=2)
        stream.write('\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
