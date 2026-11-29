"""Training-only parameter probe; no validation or test images."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from experiment import HERE, manifest, parameters, seed_int, open_rgb, process, pixel_stats, write_json

protocol = HERE / 'protocol'
rows = manifest(protocol)
pairs = 128
chosen = [sorted([r for r in rows if r['role'] == 'train' and r['label'] == label],
                 key=lambda r: seed_int('diagnostic-v1', r['image_id']))[:pairs] for label in (0, 1)]
recipes = {
    'original': (.55, 1.25, 65, 95, (0, 2)),
    'quality85_100_444': (.55, 1.25, 85, 100, (0,)),
    'quality90_100_420': (.55, 1.25, 90, 100, (0, 2)),
    'down_quality85_100_444': (.55, .95, 85, 100, (0,)),
    'wide_quality85_100_444': (.5, 1.5, 85, 100, (0,)),
}

def render(job):
    index, label = job
    image = open_rgb(chosen[label][index])
    result = []
    for recipe, (low, high, qlow, qhigh, sampling) in recipes.items():
        observations = []
        for repeat in range(3):
            seed = seed_int('diagnostic-params-v1', index, repeat)
            params = parameters(seed)
            rng = np.random.default_rng(seed_int('probe-v1', index, repeat))
            params.update(side=int(round(512*rng.uniform(low, high))), quality=int(rng.integers(qlow, qhigh+1)),
                          subsampling=int(rng.choice(sampling)))
            observations.append(pixel_stats(process(image, params)))
        result.append({'recipe': recipe, 'label': label, **{key: np.mean([r[key] for r in observations])
                                                           for key in observations[0]}})
    return result

values = []
with ThreadPoolExecutor(max_workers=6) as pool:
    for result in pool.map(render, [(i, label) for i in range(pairs) for label in (0, 1)]):
        values.extend(result)
report = {'scope': '128 training pairs only', 'recipes': {}}
for recipe in recipes:
    observations = [r for r in values if r['recipe'] == recipe]
    labels = np.array([r['label'] for r in observations])
    report['recipes'][recipe] = {}
    for key in ('parity', 'block8', 'laplacian'):
        scores = np.array([r[key] for r in observations])
        medians = [float(np.median(scores[labels == label])) for label in (0, 1)]
        auc = float(roc_auc_score(labels, scores))
        report['recipes'][recipe][key] = dict(real=medians[0], fake=medians[1], gap=abs(medians[1]-medians[0]),
                                             direction_free_auroc=max(auc,1-auc))
write_json(protocol / 'recipe_probe.json', report)
print(json.dumps(report, indent=2))
