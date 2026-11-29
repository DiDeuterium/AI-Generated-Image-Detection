"""Verify exact control compatibility and the new multistage image path."""
import importlib.util
import inspect
import json
import numpy as np
from PIL import Image
import torch
from experiment import (HERE, REPO, load_protocol, manifest, PairedTraining, loader,
                        parameters, render_training, Evaluation, PROFILES, digest)

spec=importlib.util.spec_from_file_location('round2_reference',REPO/'fqm/transfer2_20261127/experiment.py')
reference=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
config=load_protocol(HERE/'protocol')
old_config=reference.load_protocol(REPO/'fqm/transfer2_20261127/protocol')
fields=('branch','side','kernel','quality','subsampling')
for seed in range(200):
 old=reference.parameters(seed,sharpness_range=old_config['sharpness_match']['range'])
 new=parameters(seed)
 assert all(old[key]==new[key] for key in fields)
assert inspect.getsource(reference.calibrate_profiles)==inspect.getsource(__import__('experiment').calibrate_profiles)
assert inspect.getsource(reference.select_checkpoint_metrics)==inspect.getsource(__import__('experiment').select_checkpoint_metrics)
image=Image.fromarray(np.random.default_rng(5).integers(0,256,size=(512,512,3),dtype=np.uint8))
counts={'light':0,'single_history':0,'multi':0}
for seed in range(40):
 plan=parameters(seed)
 expected=reference.process(image,reference.parameters(seed))
 actual=render_training(image,plan,'history_control')
 assert actual.size==expected.size and np.array_equal(np.asarray(actual),np.asarray(expected))
 experimental=render_training(image,plan,'multi_history')
 if plan['branch']=='light':
  assert np.array_equal(np.asarray(experimental),np.asarray(image)); counts['light']+=1
 elif plan['multi']:
  assert experimental.size==(512,512) and experimental.mode=='RGB'; counts['multi']+=1
 else:
  assert np.array_equal(np.asarray(experimental),np.asarray(actual)); counts['single_history']+=1
rows=manifest(HERE/'protocol')
dataset=PairedTraining(rows,'multi_history',1,config)
assert all(len(set(order.tolist()))==3200 for order in dataset.orders)
batch=next(iter(loader(dataset,workers=2,batch=2)))
assert batch.shape==(2,2,4,3,128,128)
for profile in PROFILES:
 assert Evaluation(rows[:1],profile,config)[0].shape==(9,3,128,128)
lock=json.loads((HERE/'protocol/history_control/lock.json').read_text())
old_lock=json.loads((REPO/'fqm/transfer2_20261127/protocol/history_control/lock.json').read_text())
assert lock['reused_without_reselection'] and lock['thresholds']==old_lock['thresholds']
assert lock['checkpoint_sha256']==old_lock['checkpoint_sha256']
assert digest(HERE/'protocol'/lock['checkpoint'])==lock['checkpoint_sha256']
print(json.dumps({'checks':'PASS','baseline_parameter_seeds_checked':200,'baseline_pixel_paths_checked':40,
 'sample_branch_counts':counts,'calibration_and_selection_unchanged':True,'reused_control_lock_verified':True,
 'loader_shape':list(batch.shape),'validation_profiles':list(PROFILES)}))
