import ast
from pathlib import Path
s=Path('fqm/transfer3_20261127/experiment.py').read_text()
changes={}
changes['parameters']='''def parameters(seed, forced=None):
    rng = np.random.default_rng(seed)
    branch = forced or rng.choice(('light', 'jpeg_resize', 'resize_jpeg'), p=(.20,.50,.30))
    return {'branch':str(branch),'side':int(round(512*rng.uniform(.55,1.25))),
            'kernel':int(rng.integers(3)),'quality':int(rng.integers(65,96)),
            'subsampling':int(rng.choice((0,2)))}
'''
changes['render_training']='''def render_training(image, params, arm):
    return process(image, params)


def initial_parameter_hash(model):
    return sha256(b''.join(name.encode()+b'\\0'+p.detach().cpu().numpy().tobytes()
                          for name,p in model.named_parameters())).hexdigest()


def selected_normalization(protocol, config):
    decision = json.loads((protocol/'decision.json').read_text())
    assert decision['status']=='train_candidate'
    assert decision['protocol_sha256']==digest(protocol/'protocol.json')
    assert decision['selected_normalization'] in config['source_probe']['candidates']
    return decision['selected_normalization']
'''
changes['prepare']='''def prepare(output):
    import shutil
    parent=REPO/'fqm/transfer2_20261127/protocol'
    output.mkdir(parents=True,exist_ok=False)
    for name in ('manifest.csv','train_mapping_corrected.csv','data_checks.json'):
        shutil.copyfile(parent/name,output/name)
    checks=json.loads((output/'data_checks.json').read_text())
    assert digest(output/'manifest.csv')==checks['manifest_sha256']
    assert digest(DATA/'train_val.csv')==checks['original_split_sha256']
    assert digest(REPO/'fqm/submissions/exp-new-id-mapped-20261125.csv')==checks['reference_check']['reference_sha256']
    assert digest(DATA/'sample_submission.csv')==checks['reference_check']['template_sha256']
    audit=json.loads((HERE/'training_audit.json').read_text())
    assert audit['scope']=='labeled_8000_only_no_test'
    assert not audit['pixel_exact_cross_train_val']
    rows=manifest(output)
    groups={'w500_fake256':['real_w500','fake_native_256'],
            'mid_fake512':['real_mid','fake_native_512'],
            'small_large_fake128_1024':['real_small','real_large','fake_native_128','fake_native_1024']}
    folds={}
    training={r['image_id'] for r in rows if r['role']=='train'}
    for name,sources in groups.items():
        held=[r['image_id'] for r in rows if r['role']=='train' and r['source'] in sources]
        fit=sorted(training-set(held))
        assert not (set(fit)&set(held)) and set(fit)|set(held)==training
        folds[name]={'held_sources':sources,'fit_ids':fit,'heldout_ids':held}
    write_json(output/'source_folds.json',folds)
    write_json(output/'provenance.json',{'parent_protocol_sha256':digest(parent/'protocol.json'),
        'all_roles_preserved':True,'source_probes_use_only_original_training_6400':True,
        'review_previously_reported':True,'training_audit_sha256':digest(HERE/'training_audit.json')})
    print(json.dumps({'roles':dict(Counter(r['role'] for r in rows)),
                     'source_folds':{k:{'fit':len(v['fit_ids']),'held':len(v['heldout_ids'])} for k,v in folds.items()}}),flush=True)
'''
changes['preflight']='''def preflight(protocol,pairs=256):
    audit=json.loads((HERE/'training_audit.json').read_text())
    assert not audit['pixel_exact_cross_train_val']
    result={'gate':{'passed':True},'scope':'labeled_data_only',
            'exact_duplicate_groups':len(audit['pixel_exact_duplicate_groups']),
            'near_duplicate_candidates':len(audit['near_duplicate_candidates']),
            'pixel_feature_probe':audit['pixel_feature_probe']}
    write_json(protocol/'preflight.json',result)
    print(json.dumps(result),flush=True)
'''
changes['freeze']='''def freeze(protocol):
    assert json.loads((protocol/'preflight.json').read_text())['gate']['passed']
    parent_path=REPO/'fqm/transfer2_20261127/protocol/protocol.json'
    parent=json.loads(parent_path.read_text())
    shared=('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
            'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
            'calibration','auxiliary_calibration')
    config={key:parent[key] for key in shared}
    config['augmentation']=parent['augmentation']
    config['source_probe']={'normalizations':['batch','group1','group8'],'candidates':['group1','group8'],
        'epochs_per_fold':6,'updates_per_epoch':100,'pairs_per_epoch':1600,
        'checkpoint_selection':'fixed last epoch; no heldout epoch search',
        'selection_metric':'source-heldout native AUROC; maximize worst fold, tie mean then group1',
        'gate':{'max_fold_auc_drop':.05,'mean_gain_option':.02,'worst_drop_allowance':.01,
                'worst_gain_option':.02,'mean_drop_allowance':.005},
        'gate_logic':'(mean gain >=.02 and worst drop <=.01) OR (worst gain >=.02 and mean drop <=.005), with every fold drop <=.05',
        'no_gate_pass':'skip full training and skip all new test evaluation'}
    torch.manual_seed(config['seed'])
    config['initial_parameter_sha256']=initial_parameter_hash(PixelTexture(normalization='batch'))
    config.update(data_sha256=digest(protocol/'manifest.csv'),preflight_sha256=digest(protocol/'preflight.json'),
        source_folds_sha256=digest(protocol/'source_folds.json'),
        code_sha256={p.name:digest(p) for p in (HERE/'experiment.py',HERE/'model.py',HERE/'source_probe.py')},
        parent_protocol_sha256=digest(parent_path),parent_model_sha256=parent['code_sha256']['model.py'],
        control_reuse='parent history_control; no reselection; batch variant must match old model exactly')
    write_json(protocol/'protocol.json',config)
    print(json.dumps(config,indent=2),flush=True)
'''
changes['reuse_control']='''def reuse_control(protocol):
    import shutil
    config=load_protocol(protocol)
    parent=REPO/'fqm/transfer2_20261127/protocol'
    old_config=json.loads((parent/'protocol.json').read_text())
    shared=('seed','epochs','batch_images','patches_per_image','patch_side','updates_per_epoch','lr','min_lr',
            'weight_decay','amp','inference','additional_operating_points','stress_profiles','selection',
            'calibration','auxiliary_calibration','data_sha256','augmentation')
    for key in shared:assert config[key]==old_config[key],key
    assert digest(parent/'protocol.json')==config['parent_protocol_sha256']
    source=parent/'history_control'
    lock=json.loads((source/'lock.json').read_text())
    assert digest(parent/lock['checkpoint'])==lock['checkpoint_sha256']
    torch.manual_seed(config['seed'])
    fresh=PixelTexture(normalization='batch')
    state_hash=sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in fresh.state_dict().values())).hexdigest()
    assert state_hash==lock['initial_weights_sha256']
    assert initial_parameter_hash(fresh)==config['initial_parameter_sha256']
    weights=list(source.glob('epoch-*.pt'))
    logs=json.loads((source/'epochs.json').read_text())
    assert len(weights)==len(logs)==24 and sum(r['updates'] for r in logs)==4800
    output=protocol/'history_control';output.mkdir(exist_ok=False)
    for path in [*weights,source/'epochs.json',source/'calibration.json',source/'review.json',*source.glob('review_*_scores.csv')]:
        shutil.copyfile(path,output/path.name)
    lock.update(reused_from_lock_sha256=digest(source/'lock.json'),original_checkpoint_protocol_sha256=lock['protocol_sha256'],
        protocol_sha256=digest(protocol/'protocol.json'),reused_without_reselection=True,normalization='batch',
        initial_parameter_sha256=config['initial_parameter_sha256'])
    with (output/'lock.json').open('x') as stream:json.dump(lock,stream,indent=2)
    print(json.dumps({'control_reuse':'PASS','weights':24,'normalization':'batch'}),flush=True)


def finalize(protocol,workers):
    from source_probe import choose
    decision=choose(protocol)
    if decision['status']!='train_candidate':
        print(json.dumps(decision),flush=True)
        return
    # No diagnostic weights are loaded: train() initializes a fresh model on all 6400 images.
    train(protocol,'candidate',workers)
'''
# Replace functions and remove the rejected multistage augmentation.
lines=s.splitlines(keepends=True)
for n in sorted([n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in changes],key=lambda n:n.lineno,reverse=True):
 lines[n.lineno-1:n.end_lineno]=[changes[n.name]+'\n']
s=''.join(lines)
lines=s.splitlines(keepends=True)
for n in sorted([n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='complete_history'],key=lambda n:n.lineno,reverse=True):
 lines[n.lineno-1:n.end_lineno]=[]
s=''.join(lines)
s=s.replace("ARMS = ('history_control', 'multi_history')","ARMS = ('history_control', 'candidate')")
s=s.replace("correct['multi_history'].astype(float)","correct['candidate'].astype(float)")
s=s.replace("PairedTraining(rows, 'multi_history', 1, config)","PairedTraining(rows, 'candidate', 1, config)")
s=s.replace("    assert config['preflight_sha256'] == digest(protocol / 'preflight.json')", "    assert config['preflight_sha256'] == digest(protocol / 'preflight.json')\n    assert config['source_folds_sha256'] == digest(protocol / 'source_folds.json')")
# Full training factory and immutable provenance.
start=s.index('def train(protocol, arm, workers):');end=s.index('def evaluate(protocol, workers):')
prefix=s[:start];body=s[start:end];suffix=s[end:]
body=body.replace("    model = PixelTexture().to(device)", "    normalization = 'batch' if arm=='history_control' else selected_normalization(protocol,config)\n    model = PixelTexture(normalization=normalization).to(device)\n    parameter_hash=initial_parameter_hash(model)\n    assert parameter_hash==config['initial_parameter_sha256']")
body=body.replace("    lock = {'arm': arm,", "    lock = {'normalization':normalization,'initial_parameter_sha256':parameter_hash,\n            'decision_sha256':digest(protocol/'decision.json'), 'arm': arm,")
body=body.replace("'protocol_sha256': digest(protocol / 'protocol.json'),\n                    'rng_torch'", "'protocol_sha256': digest(protocol / 'protocol.json'),\n                    'normalization':normalization,'decision_sha256':digest(protocol/'decision.json'),\n                    'rng_torch'")
s=prefix+body+suffix
# Do not touch test images or reference labels when train-only source evidence fails.
needle="def evaluate(protocol, workers):\n    config = load_protocol(protocol)"
replacement="""def evaluate(protocol, workers):
    config = load_protocol(protocol)
    decision=json.loads((protocol/'decision.json').read_text())
    assert decision['protocol_sha256']==digest(protocol/'protocol.json')
    if decision['status']!='train_candidate':
        report={'status':'skipped','reason':'No candidate met preregistered train-only source-transfer gate',
                'test_images_read':False,'reference_labels_read':False,'decision':decision}
        write_json(protocol/'evaluation_skipped.json',report)
        print(json.dumps(report),flush=True)
        return"""
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("assert len({lock['initial_weights_sha256'] for lock in locks.values()}) == 1", "assert len({lock['initial_parameter_sha256'] for lock in locks.values()})==1\n    assert locks['candidate']['decision_sha256']==digest(protocol/'decision.json')\n    assert locks['candidate']['normalization']==decision['selected_normalization']")
s=s.replace("        model = PixelTexture().to(device)","        model = PixelTexture(normalization=locks[arm]['normalization']).to(device)")
s=s.replace("choices=('prepare', 'preflight', 'freeze', 'reuse-control', 'smoke', 'train', 'evaluate')", "choices=('prepare', 'preflight', 'freeze', 'reuse-control', 'smoke', 'probe', 'finalize', 'train', 'evaluate')")
s=s.replace("    parser.add_argument('--workers'", "    parser.add_argument('--workers'") if False else s
s=s.replace("    parser.add_argument('--workers',", "    parser.add_argument('--normalization', choices=('batch', 'group1', 'group8'))\n    parser.add_argument('--workers',")
s=s.replace("    elif args.command == 'smoke':", "    elif args.command == 'probe':\n        from source_probe import run_probe\n        run_probe(args.protocol,args.normalization,args.workers)\n    elif args.command == 'finalize':\n        finalize(args.protocol,args.workers)\n    elif args.command == 'smoke':")
assert "parser.add_argument('--normalization'" in s
ast.parse(s)
Path('fqm/transfer4_20261127/experiment.py').write_text(s)
