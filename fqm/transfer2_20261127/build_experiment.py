"""Create a separate second-round runner without modifying the first experiment."""
import ast
from pathlib import Path
old=Path('fqm/transfer_20261127/experiment.py').read_text()
changes={}
changes['prepare']='''def prepare(output):
    # Reuse the original fixed roles; no re-splitting after observing performance.
    import shutil
    parent = REPO / 'fqm/transfer_20261127/protocol'
    output.mkdir(parents=True, exist_ok=False)
    for name in ('manifest.csv', 'train_mapping_corrected.csv', 'data_checks.json'):
        shutil.copyfile(parent / name, output / name)
    checks = json.loads((output / 'data_checks.json').read_text())
    assert digest(output / 'manifest.csv') == checks['manifest_sha256']
    assert digest(DATA / 'train_val.csv') == checks['original_split_sha256']
    ref = REPO / 'fqm/submissions/exp-new-id-mapped-20261125.csv'
    assert digest(ref) == checks['reference_check']['reference_sha256']
    assert digest(DATA / 'sample_submission.csv') == checks['reference_check']['template_sha256']
    rows = manifest(output)
    sharpness = np.array([r['laplacian'] for r in rows if r['role'] == 'train'])
    targets = {'range': np.quantile(sharpness, [.20, .80]).tolist(),
               'distribution': 'log uniform, exact paired target across labels',
               'source': 'only 6400 training images, pooled class-balanced raw sharpness',
               'blur_radius': 1.5, 'max_gain': 6., 'solver_steps': 9}
    write_json(output / 'sharpness_targets.json', targets)
    write_json(output / 'provenance.json', {'parent_protocol_sha256': digest(parent / 'protocol.json'),
               'original_roles_reused': True, 'review_role_previously_reported_in_round_1': True,
               'no_test_images_or_scores_used_for_recipe': True})
    print(json.dumps({'roles': dict(Counter(r['role'] for r in rows)), 'targets': targets}), flush=True)
'''
changes['parameters']='''def parameters(seed, forced=None, sharpness_range=(.0127, .0780)):
    rng = np.random.default_rng(seed)
    branch = forced or rng.choice(('light', 'jpeg_resize', 'resize_jpeg'), p=(.20, .50, .30))
    params = {'branch': str(branch), 'side': int(round(512 * rng.uniform(.55, 1.25))),
              'kernel': int(rng.integers(3)), 'quality': int(rng.integers(65, 96)),
              'subsampling': int(rng.choice((0, 2)))}
    params['target_laplacian'] = float(np.exp(rng.uniform(*np.log(sharpness_range))))
    return params
'''
changes['process']='''def process(image, params):
    branch = params['branch']
    if branch == 'light':
        return image
    if branch in ('canvas_chain', 'soft_chain'):
        # Validation-only profiles: JPEG + down/up history, ending on the actual 512px canvas.
        if branch == 'soft_chain':
            image = image.filter(ImageFilter.GaussianBlur(radius=.6))
        image = jpeg(image, params['quality'], params['subsampling'])
        image = image.resize((params['side'], params['side']), KERNELS[params['kernel']])
        if branch == 'canvas_chain':
            image = jpeg(image, 92, 0)
        return image.resize((512, 512), Image.Resampling.LANCZOS)
    def resize(x):
        return x.resize((params['side'], params['side']), KERNELS[params['kernel']])
    def compress(x):
        return jpeg(x, params['quality'], params['subsampling'])
    if branch == 'jpeg_resize':
        return resize(compress(image))
    if branch == 'resize_jpeg':
        return compress(resize(image))
    raise ValueError(params)


def laplacian_field(gray):
    return (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
            - gray[1:-1, :-2] - gray[1:-1, 2:]) / 255


def match_sharpness(image, target, settings):
    # All decisions use pixels and a label-independent target; no label/source input.
    rgb = np.asarray(image, dtype=np.float32)
    base = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=settings['blur_radius'])), dtype=np.float32)
    luma = np.array([.299, .587, .114], dtype=np.float32)
    low = laplacian_field(base @ luma)
    delta = laplacian_field(rgb @ luma) - low
    lower, upper = 0., settings['max_gain']
    for _ in range(settings['solver_steps']):
        middle = .5 * (lower + upper)
        if float(np.abs(low + middle * delta).mean()) < target:
            lower = middle
        else:
            upper = middle
    gain = .5 * (lower + upper)
    output = np.clip(np.rint(base + gain * (rgb - base)), 0, 255).astype(np.uint8)
    clipping = float(np.mean((output == 0) | (output == 255)))
    return Image.fromarray(output), {'gain': gain, 'target': target, 'clipped_fraction': clipping}
'''
changes['preflight']='''def preflight(protocol, pairs=256):
    rows = manifest(protocol)
    settings = json.loads((protocol / 'sharpness_targets.json').read_text())
    chosen = [sorted([r for r in rows if r['role'] == 'train' and r['label'] == label],
                     key=lambda r: seed_int('sharpness-diagnostic-v2', r['image_id']))[:pairs] for label in (0, 1)]
    def render(job):
        index, label = job
        row = chosen[label][index]
        image = open_rgb(row)
        values = []
        for repeat in range(3):
            params = parameters(seed_int('diagnostic-target-v2', index, repeat), sharpness_range=settings['range'])
            history = process(image, params)
            matched, info = match_sharpness(history, params['target_laplacian'], settings)
            for name, changed in (('raw', image), ('history_control', history), ('sharpness_match', matched)):
                values.append({'image_id': row['image_id'], 'label': label, 'source': row['source'],
                               'repeat': repeat, 'processing': name, **pixel_stats(changed),
                               'target': info['target'], 'gain': info['gain'] if name == 'sharpness_match' else 1.,
                               'clipped_fraction': info['clipped_fraction'] if name == 'sharpness_match' else 0.})
        return values
    values = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(render, [(i, label) for i in range(pairs) for label in (0, 1)]):
            values.extend(result)
    write_csv(protocol / 'preflight_samples.csv', values)
    report = {}
    for name in ('raw', 'history_control', 'sharpness_match'):
        # Aggregate repeats per image; individual draws are retained in the CSV.
        byimage = defaultdict(list)
        for row in values:
            if row['processing'] == name:
                byimage[row['image_id']].append(row)
        aggregated = [dict(label=group[0]['label'], **{key: float(np.mean([r[key] for r in group]))
                     for key in ('parity', 'block8', 'laplacian')}) for group in byimage.values()]
        labels = np.array([r['label'] for r in aggregated])
        report[name] = {}
        for key in ('parity', 'block8', 'laplacian'):
            scores = np.array([r[key] for r in aggregated])
            medians = [float(np.median(scores[labels == label])) for label in (0, 1)]
            auc = float(roc_auc_score(labels, scores))
            report[name][key] = {'real_median': medians[0], 'fake_median': medians[1],
                                 'absolute_median_gap': abs(medians[1]-medians[0]),
                                 'direction_free_auroc': max(auc, 1-auc)}
    a, b = report['history_control'], report['sharpness_match']
    reduction = 1-b['laplacian']['absolute_median_gap']/max(1e-8, a['laplacian']['absolute_median_gap'])
    matches = [r for r in values if r['processing'] == 'sharpness_match']
    error = np.median([abs(r['laplacian']-r['target'])/r['target'] for r in matches])
    gate = {'criteria': 'sharpness median-gap reduction >=60%, sharpness direction-free AUROC <=0.60, parity AUROC increases <=0.03, median target error <=20%',
            'sharpness_gap_reduction': float(reduction), 'median_relative_target_error': float(error),
            'sharpness_direction_free_auroc': b['laplacian']['direction_free_auroc'],
            'parity_auroc_increase': b['parity']['direction_free_auroc']-a['parity']['direction_free_auroc']}
    gate['passed'] = bool(reduction >= .60 and error <= .20 and gate['sharpness_direction_free_auroc'] <= .60
                          and gate['parity_auroc_increase'] <= .03)
    report.update(gate=gate, pairs=pairs, repeats=3, scope='training_only', settings=settings)
    write_json(protocol / 'preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not gate['passed']:
        raise RuntimeError('Sharpness augmentation gate failed; do not start full training')
'''
changes['freeze']='''def freeze(protocol):
    assert json.loads((protocol / 'preflight.json').read_text())['gate']['passed']
    parent = json.loads((REPO / 'fqm/transfer_20261127/protocol/protocol.json').read_text())
    config = {key: parent[key] for key in ('seed', 'epochs', 'batch_images', 'patches_per_image', 'patch_side',
              'updates_per_epoch', 'lr', 'min_lr', 'weight_decay', 'amp', 'inference', 'additional_operating_points')}
    config['augmentation'] = parent['augmentation']
    config['sharpness_match'] = json.loads((protocol / 'sharpness_targets.json').read_text())
    config['stress_profiles'] = parent['stress_profiles']
    config['stress_profiles'].update({
        'canvas_chain': {'branch': 'canvas_chain', 'side': 421, 'kernel': 1, 'quality': 86, 'subsampling': 2},
        'soft_chain': {'branch': 'soft_chain', 'side': 457, 'kernel': 2, 'quality': 83, 'subsampling': 0}})
    config['selection'] = 'maximize worst AUROC of five profiles plus native sharp-reversal diagnostic; tie native AUROC then earlier epoch'
    config['calibration'] = 'primary maximizes worst-profile balanced accuracy on calibration only, ties mean accuracy, nearest .5 then larger threshold'
    config['auxiliary_calibration'] = 'native_only; real_80 and real_90 use maximum per-profile real quantile threshold'
    config.update(data_sha256=digest(protocol / 'manifest.csv'),
                  preflight_sha256=digest(protocol / 'preflight.json'),
                  code_sha256={p.name: digest(p) for p in (HERE / 'experiment.py', HERE / 'model.py')},
                  parent_protocol_sha256=digest(REPO / 'fqm/transfer_20261127/protocol/protocol.json'))
    write_json(protocol / 'protocol.json', config)
    print(json.dumps(config, indent=2), flush=True)
'''
# Replace top-level functions without touching unrelated training/evaluation plumbing.
lines=old.splitlines(keepends=True)
tree=ast.parse(old)
for node in sorted([n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in changes],key=lambda n:n.lineno,reverse=True):
    lines[node.lineno-1:node.end_lineno]=[changes[node.name]+'\n']
s=''.join(lines)
s=s.replace('from PIL import Image','from PIL import Image, ImageFilter')
s=s.replace("ARMS = ('control', 'history_mix')", "ARMS = ('history_control', 'sharpness_match')")
s=s.replace("PROFILES = ('native', 'jpeg_resize', 'resize_jpeg')", "PROFILES = ('native', 'jpeg_resize', 'resize_jpeg', 'canvas_chain', 'soft_chain')")
s=s.replace("params = parameters(seed)\n        if self.arm == 'control':\n            params['branch'] = 'light'", "params = parameters(seed, sharpness_range=self.config['sharpness_match']['range'])")
s=s.replace("            changed = process(open_rgb(row), params)\n            rendered.append", "            changed = process(open_rgb(row), params)\n            if self.arm == 'sharpness_match':\n                changed, _ = match_sharpness(changed, params['target_laplacian'], self.config['sharpness_match'])\n            rendered.append")
start=s.index("    scores = predict(model, calibration, 'native', config, device, workers)\n",s.index('def train('))
end=s.index('    lock = {',start)
s=s[:start]+'''    calibration_scores = {profile: predict(model, calibration, profile, config, device, workers) for profile in PROFILES}
    thresholds, calibration_objective = calibrate_profiles(labels, calibration_scores)
    scores = calibration_scores['native']
'''+s[end:]
s=s.replace("'calibrated_on': 'calibrate_only', 'test_accessed': False,", "'calibrated_on': 'calibrate_only', 'calibration_objective': calibration_objective, 'test_accessed': False,")
s=s.replace("    calibration_report = {name: breakdown(calibration, scores, t) for name, t in thresholds.items()}\n", "    calibration_report = {profile: {name: breakdown(calibration, value, t) for name, t in thresholds.items()}\n                          for profile, value in calibration_scores.items()}\n")
s=s.replace("correct['history_mix'].astype(float) - correct['control'].astype(float)", "correct['sharpness_match'].astype(float) - correct['history_control'].astype(float)")
s=s.replace("PairedTraining(rows, 'control', 1, config)", "PairedTraining(rows, 'history_control', 1, config)")
s=s.replace("PairedTraining(rows, 'history_mix', 1, config)", "PairedTraining(rows, 'sharpness_match', 1, config)")
# Threshold candidates include every distinct calibration score in every predeclared profile.
helper='''def calibrate_profiles(labels, scores):
    labels = np.asarray(labels)
    assert len(set(labels.tolist())) == 2
    concatenated = np.concatenate(list(scores.values()))
    candidates = np.r_[0., np.unique(concatenated), np.nextafter(concatenated.max(), np.inf), 1.]
    # Vectorized predictions over roughly 2000 candidates x 5 x 400 samples.
    risks = []
    for values in scores.values():
        predicted = values[None, :] >= candidates[:, None]
        balanced = .5 * (np.mean(~predicted[:, labels == 0], axis=1) + np.mean(predicted[:, labels == 1], axis=1))
        risks.append(balanced)
    risks = np.stack(risks, axis=1)
    best = max(range(len(candidates)), key=lambda i: (float(risks[i].min()), float(risks[i].mean()),
                                                    -abs(float(candidates[i])-.5), float(candidates[i])))
    native = scores['native']
    native_index = max(range(len(candidates)), key=lambda i: (float(np.mean((native >= candidates[i]) == labels)),
                         -abs(float(candidates[i])-.5), float(candidates[i])))
    thresholds = {'primary': float(candidates[best]), 'native_only': float(candidates[native_index])}
    for target in (.8, .9):
        thresholds[f'real_{int(target*100)}'] = max(threshold_for_real(labels, values, target) for values in scores.values())
    return thresholds, {'worst_profile_balanced_accuracy': float(risks[best].min()),
                         'mean_profile_balanced_accuracy': float(risks[best].mean()),
                         'by_profile': dict(zip(scores, risks[best].tolist()))}


'''
s=s.replace('def train(protocol, arm, workers):',helper+'def train(protocol, arm, workers):')
assert "self.arm == 'control'" not in s
assert "history_mix" not in s
ast.parse(s)
Path('fqm/transfer2_20261127/experiment.py').write_text(s)
