"""Generate the round-three runner while retaining previous experiments unchanged."""
import ast
from pathlib import Path
s=Path('fqm/transfer2_20261127/experiment.py').read_text()
changes={}
changes['parameters']='''def parameters(seed, forced=None):
    rng = np.random.default_rng(seed)
    branch = forced or rng.choice(('light', 'jpeg_resize', 'resize_jpeg'), p=(.20, .50, .30))
    params = {'branch': str(branch), 'side': int(round(512 * rng.uniform(.55, 1.25))),
              'kernel': int(rng.integers(3)), 'quality': int(rng.integers(65, 96)),
              'subsampling': int(rng.choice((0, 2)))}
    # Keep all baseline draws identical, then add independent shared history draws.
    params.update(multi=bool(rng.random() < .75 and branch != 'light'),
                  extra_jpeg=bool(rng.random() < .5), extra_quality=int(rng.integers(72, 99)),
                  extra_subsampling=int(rng.choice((0, 2))),
                  phase_crop=[int(v) for v in rng.integers(0, 8, size=4)],
                  final_kernel=int(rng.choice((0, 1, 2), p=(.25, .25, .50))))
    return params


def complete_history(image, params):
    if params['extra_jpeg']:
        image = jpeg(image, params['extra_quality'], params['extra_subsampling'])
    left, top, right, bottom = params['phase_crop']
    width, height = image.size
    image = image.crop((left, top, width-right, height-bottom))
    return image.resize((512, 512), KERNELS[params['final_kernel']])


def render_training(image, params, arm):
    image = process(image, params)
    if arm == 'multi_history' and params['multi']:
        image = complete_history(image, params)
    return image
'''
changes['prepare']='''def prepare(output):
    import shutil
    parent = REPO / 'fqm/transfer2_20261127/protocol'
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
    write_json(output / 'provenance.json', {'parent_protocol_sha256': digest(parent / 'protocol.json'),
        'roles_reused_without_resplitting': True, 'control_reused_without_reselection': True,
        'review_role_previously_reported': True, 'test_inputs_used_for_recipe': False})
    print(json.dumps({'roles': dict(Counter(r['role'] for r in rows)), 'source': str(parent)}), flush=True)
'''
changes['preflight']='''def preflight(protocol, pairs=256):
    rows = manifest(protocol)
    chosen = [sorted([r for r in rows if r['role'] == 'train' and r['label'] == label],
                     key=lambda r: seed_int('multihistory-diagnostic-v3', r['image_id']))[:pairs] for label in (0, 1)]
    def render(job):
        index, label = job
        row = chosen[label][index]
        image = open_rgb(row)
        records = []
        for repeat in range(3):
            params = parameters(seed_int('multihistory-params-v3', index, repeat))
            plan_hash = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
            images = [('raw', image), ('history_control', render_training(image, params, 'history_control')),
                      ('multi_history', render_training(image, params, 'multi_history'))]
            for name, changed in images:
                stats = pixel_stats(changed)
                tiles = patches(changed, seed=seed_int('diagnostic-crops-v3', index, repeat), count=4)
                tile_stats = [pixel_stats(Image.fromarray(tile.transpose(1, 2, 0))) for tile in tiles]
                records.append({'image_id': row['image_id'], 'label': label, 'source': row['source'],
                    'repeat': repeat, 'processing': name, 'multi': int(params['multi']),
                    'plan_sha256': plan_hash, 'output_side': changed.width, **stats,
                    'patch_parity': float(np.mean([v['parity'] for v in tile_stats])),
                    'patch_laplacian': float(np.mean([v['laplacian'] for v in tile_stats]))})
        return records
    values = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(render, [(i, label) for i in range(pairs) for label in (0, 1)]):
            values.extend(result)
    write_csv(protocol / 'preflight_samples.csv', values)
    report = {}
    for name in ('raw', 'history_control', 'multi_history'):
        byimage = defaultdict(list)
        for row in values:
            if row['processing'] == name:
                byimage[row['image_id']].append(row)
        aggregated = [dict(label=group[0]['label'], **{key: float(np.mean([r[key] for r in group]))
            for key in ('parity', 'block8', 'laplacian', 'patch_parity', 'patch_laplacian')}) for group in byimage.values()]
        labels = np.array([r['label'] for r in aggregated])
        report[name] = {}
        for key in ('parity', 'block8', 'laplacian', 'patch_parity', 'patch_laplacian'):
            scores = np.array([r[key] for r in aggregated])
            medians = [float(np.median(scores[labels == label])) for label in (0, 1)]
            auc = float(roc_auc_score(labels, scores))
            report[name][key] = {'real_median': medians[0], 'fake_median': medians[1],
                'absolute_median_gap': abs(medians[1]-medians[0]), 'direction_free_auroc': max(auc, 1-auc)}
    base, treatment = report['history_control'], report['multi_history']
    reduction = 1 - treatment['parity']['absolute_median_gap']/max(1e-8, base['parity']['absolute_median_gap'])
    retention = min(treatment['laplacian'][f'{label}_median']/base['laplacian'][f'{label}_median'] for label in ('real','fake'))
    gate = {'criteria': 'parity median-gap reduction >=20%; full-image and patch parity AUROC increase <=0.02; sharpness retention >=25%',
            'parity_gap_reduction': float(reduction), 'sharpness_retention_min': float(retention),
            'parity_auroc_increase': treatment['parity']['direction_free_auroc']-base['parity']['direction_free_auroc'],
            'patch_parity_auroc_increase': treatment['patch_parity']['direction_free_auroc']-base['patch_parity']['direction_free_auroc']}
    gate['passed'] = bool(reduction >= .20 and retention >= .25 and gate['parity_auroc_increase'] <= .02
                          and gate['patch_parity_auroc_increase'] <= .02)
    report.update(gate=gate, pairs=pairs, repeats=3, scope='training_only',
                  multi_fraction=float(np.mean([r['multi'] for r in values if r['processing']=='multi_history'])))
    write_json(protocol / 'preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not gate['passed']:
        raise RuntimeError('Multistage augmentation gate failed; do not start full training')
'''
changes['freeze']='''def freeze(protocol):
    assert json.loads((protocol / 'preflight.json').read_text())['gate']['passed']
    parent_path = REPO / 'fqm/transfer2_20261127/protocol/protocol.json'
    parent = json.loads(parent_path.read_text())
    shared = ('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
              'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
              'calibration','auxiliary_calibration')
    config = {key: parent[key] for key in shared}
    config['augmentation'] = {'baseline': parent['augmentation'],
        'conditional_multistage_probability_given_nonlight': .75,
        'expected_mixture': {'raw_light': .20, 'single_history': .20, 'multistage': .60},
        'optional_extra_jpeg_probability': .50, 'extra_jpeg_quality_inclusive': [72,98],
        'extra_subsampling': [0,2], 'phase_crop_pixels_per_edge_inclusive': [0,7],
        'final_side': 512, 'final_kernel_probabilities': {'bilinear': .25,'bicubic': .25,'lanczos': .50},
        'all_draws_exactly_paired_across_labels': True, 'sharpness_matching': False, 'blur_augmentation': False}
    config.update(data_sha256=digest(protocol/'manifest.csv'), preflight_sha256=digest(protocol/'preflight.json'),
        code_sha256={p.name:digest(p) for p in (HERE/'experiment.py',HERE/'model.py')},
        parent_protocol_sha256=digest(parent_path), control_reuse='parent history_control lock; no new selection or calibration')
    write_json(protocol/'protocol.json', config)
    print(json.dumps(config, indent=2), flush=True)


def reuse_control(protocol):
    import shutil
    config = load_protocol(protocol)
    parent = REPO / 'fqm/transfer2_20261127/protocol'
    old_config = json.loads((parent/'protocol.json').read_text())
    shared = ('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
              'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
              'calibration','auxiliary_calibration','data_sha256')
    for key in shared:
        assert config[key] == old_config[key], f'Cannot reuse control with changed {key}'
    assert config['code_sha256']['model.py'] == old_config['code_sha256']['model.py']
    assert digest(parent/'protocol.json') == config['parent_protocol_sha256']
    source = parent/'history_control'
    lock = json.loads((source/'lock.json').read_text())
    assert lock['protocol_sha256'] == config['parent_protocol_sha256']
    assert digest(parent/lock['checkpoint']) == lock['checkpoint_sha256']
    logs = json.loads((source/'epochs.json').read_text())
    assert len(logs) == 24 and sum(r['updates'] for r in logs) == 4800
    weights = list(source.glob('epoch-*.pt'))
    assert len(weights) == 24
    output = protocol/'history_control'
    output.mkdir(exist_ok=False)
    # Copy training/validation artifacts only. No test scores or test results are accessed.
    for path in [*weights, source/'epochs.json', source/'calibration.json', source/'review.json',
                 *source.glob('review_*_scores.csv')]:
        shutil.copyfile(path, output/path.name)
    lock.update(reused_from_lock_sha256=digest(source/'lock.json'),
                original_checkpoint_protocol_sha256=lock['protocol_sha256'],
                protocol_sha256=digest(protocol/'protocol.json'), reused_without_reselection=True)
    with (output/'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)
        stream.write('\\n')
    assert digest(protocol/lock['checkpoint']) == lock['checkpoint_sha256']
    print(json.dumps({'control_reuse':'PASS','weights':24,'training_updates':4800,'lock':lock}),flush=True)
'''
lines=s.splitlines(keepends=True)
for node in sorted([n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in changes],key=lambda n:n.lineno,reverse=True):
    lines[node.lineno-1:node.end_lineno]=[changes[node.name]+'\n']
s=''.join(lines)
# Remove the rejected sharpness mechanism entirely from this runner.
lines=s.splitlines(keepends=True)
for node in sorted([n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in ('laplacian_field','match_sharpness')],key=lambda n:n.lineno,reverse=True):
    lines[node.lineno-1:node.end_lineno]=[]
s=''.join(lines)
s=s.replace("ARMS = ('history_control', 'sharpness_match')", "ARMS = ('history_control', 'multi_history')")
s=s.replace("params = parameters(seed, sharpness_range=self.config['sharpness_match']['range'])", "params = parameters(seed)")
s=s.replace("            changed = process(open_rgb(row), params)\n            if self.arm == 'sharpness_match' and params['branch'] != 'light':\n                changed, _ = match_sharpness(changed, params['target_laplacian'], self.config['sharpness_match'])", "            changed = render_training(open_rgb(row), params, self.arm)")
s=s.replace("correct['sharpness_match'].astype(float)","correct['multi_history'].astype(float)")
s=s.replace("PairedTraining(rows, 'sharpness_match', 1, config)", "PairedTraining(rows, 'multi_history', 1, config)")
s=s.replace("choices=('prepare', 'preflight', 'freeze', 'smoke', 'train', 'evaluate')", "choices=('prepare', 'preflight', 'freeze', 'reuse-control', 'smoke', 'train', 'evaluate')")
s=s.replace("    elif args.command == 'smoke':", "    elif args.command == 'reuse-control':\n        reuse_control(args.protocol)\n    elif args.command == 'smoke':")
assert 'sharpness_range=' not in s
assert 'match_sharpness(' not in s
ast.parse(s)
Path('fqm/transfer3_20261127/experiment.py').write_text(s)
