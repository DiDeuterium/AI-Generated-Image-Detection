"""Check norm controls, source isolation, and the no-test-evaluation gate."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import experiment as exp
from source_probe import SourcePairs,source_rows,source_gain_passes

torch.set_num_threads(4)
protocol=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else exp.HERE/'protocol'
config=exp.load_protocol(protocol)
models={}
for kind in config['source_probe']['normalizations']:
 torch.manual_seed(config['seed']);model=exp.PixelTexture(normalization=kind)
 assert exp.initial_parameter_hash(model)==config['initial_parameter_sha256']
 assert sum(p.numel() for p in model.parameters())==216636
 if kind!='batch':assert not any(isinstance(m,nn.BatchNorm2d) for m in model.modules())
 models[kind]=model
spec=importlib.util.spec_from_file_location('old_architecture',exp.REPO/'fqm/transfer3_20261127/model.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
original=ref.PixelTexture().eval();models['batch'].load_state_dict(original.state_dict())
inputs=torch.randint(0,256,(2,4,3,128,128),dtype=torch.uint8)
with torch.inference_mode():
 torch.testing.assert_close(models['batch'].eval()(inputs),original(inputs),atol=1e-7,rtol=1e-6)
for kind in ('group1','group8'):
 model=models[kind]
 logits=model(inputs);loss=nn.functional.cross_entropy(logits,torch.tensor([0,1]));loss.backward()
 assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 model.eval()
 alternative=inputs.clone();alternative[1]=255-alternative[1]
 with torch.inference_mode():
  torch.testing.assert_close(model(inputs)[0],model(alternative)[0],atol=1e-6,rtol=1e-5)
  torch.testing.assert_close(model(inputs),model(inputs[:,[3,1,0,2]]),atol=1e-6,rtol=1e-5)
rows=exp.manifest(protocol);validation={r['image_id'] for r in rows if r['role']!='train'}
folds=json.loads((protocol/'source_folds.json').read_text());counts={}
for fold in folds:
 fit,held=source_rows(protocol,fold)
 assert not ({r['image_id'] for r in fit+held}&validation)
 data=SourcePairs(fit,fold,1,config)
 assert len(data)==1600 and all(len(order)==1600 for order in data.orders)
 assert all(int(order.max())<len(group) for order,group in zip(data.orders,data.groups))
 counts[fold]={'fit':len(fit),'held':len(held)}
batch=next(iter(exp.loader(data,workers=2,batch=2)))
assert batch.shape==(2,2,4,3,128,128)
gate=config['source_probe']['gate']
assert source_gain_passes([.8,.75,.7],[.82,.78,.74],gate)[0]
assert not source_gain_passes([.8,.75,.7],[.9,.85,.6],gate)[0]
assert not source_gain_passes([.8,.75,.7],[.8,.75,.7],gate)[0]
# An unpromising run must return before any CSV parsing, pixel loading, or model creation.
skip=exp.HERE/(protocol.name+'_check_skip');skip.mkdir(exist_ok=False)
for name in ('protocol.json','manifest.csv','source_folds.json','preflight.json'):
 shutil.copyfile(protocol/name,skip/name)
(skip/'decision.json').write_text(json.dumps({'status':'no_source_transfer_gain',
 'protocol_sha256':exp.digest(skip/'protocol.json')}))
def forbidden(*args,**kwargs):raise AssertionError('skipped evaluation touched data or model')
old_read,old_pixels,old_model=exp.read_csv,exp.open_rgb,exp.PixelTexture
exp.read_csv=exp.open_rgb=exp.PixelTexture=forbidden
try:exp.evaluate(skip,0)
finally:exp.read_csv,exp.open_rgb,exp.PixelTexture=old_read,old_pixels,old_model
assert not (skip/'test_evaluation_started.json').exists()
assert (skip/'evaluation_skipped.json').is_file()
lock=json.loads((protocol/'history_control/lock.json').read_text())
assert lock['initial_parameter_sha256']==config['initial_parameter_sha256'] and lock['reused_without_reselection']
print(json.dumps({'checks':'PASS','normalizations':list(models),'same_parameter_count':216636,
 'source_folds':counts,'source_holdouts_exclude_all_validation_roles':True,
 'gate_rejects_collapse_and_no_gain':True,'skip_does_not_read_test_or_create_model':True}))
