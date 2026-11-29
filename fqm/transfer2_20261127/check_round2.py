"""Check new augmentation edge cases and domain-robust calibration before training."""
import json
import numpy as np
from PIL import Image
import torch
from experiment import (HERE, load_protocol, manifest, PairedTraining, loader, parameters,
                        match_sharpness, pixel_stats, calibrate_profiles, metrics, PROFILES)

config=load_protocol(HERE/'protocol')
torch.set_num_threads(4)
settings=config['sharpness_match']
rng=np.random.default_rng(7)
noise=Image.fromarray(rng.integers(30,220,size=(192,192,3),dtype=np.uint8))
matched, info=match_sharpness(noise,.035,settings)
assert matched.size==noise.size and matched.mode=='RGB'
assert abs(pixel_stats(matched)['laplacian']-.035)/.035 < .10
constant=Image.new('RGB',(128,128),(100,100,100))
result,_=match_sharpness(constant,.035,settings)
assert np.array_equal(np.asarray(result),np.asarray(constant))
labels=np.array([0,0,1,1])
scores={'native':np.array([.1,.3,.6,.9]),'shift':np.array([0.,.2,.4,.7])}
thresholds,objective=calibrate_profiles(labels,scores)
assert objective['worst_profile_balanced_accuracy']==1.
assert all(metrics(labels,s,thresholds['primary'])['accuracy']==1. for s in scores.values())
for target in (.8,.9):
 assert all(metrics(labels,s,thresholds[f'real_{int(target*100)}'])['real_recall']>=target for s in scores.values())
permutation=np.array([2,0,3,1])
again,_=calibrate_profiles(labels[permutation],{k:v[permutation] for k,v in scores.items()})
assert thresholds==again
rows=manifest(HERE/'protocol')
base=PairedTraining(rows,'history_control',1,config)
experiment=PairedTraining(rows,'sharpness_match',1,config)
assert all(np.array_equal(a,b) for a,b in zip(base.orders,experiment.orders))
# The native-light branch must remain byte-identical across both treatments.
from experiment import seed_int
light_index=next(i for i in range(3200) if parameters(seed_int('train-processing-v1',42,1,i),
                           sharpness_range=settings['range'])['branch']=='light')
assert np.array_equal(base[light_index],experiment[light_index])
batch=next(iter(loader(experiment,workers=2,batch=2)))
assert batch.shape==(2,2,4,3,128,128)
for profile in PROFILES:
 from experiment import Evaluation
 pixels=Evaluation(rows[:1],profile,config)[0]
 assert pixels.shape==(9,3,128,128) and pixels.dtype==np.uint8
print(json.dumps({'checks':'PASS','target_sharpness':pixel_stats(matched)['laplacian'],
 'robust_calibration_example':objective,'preserved_light_index':light_index,
 'loader_shape':list(batch.shape),'stress_profiles':list(PROFILES)}))
