"""Post hoc comparisons, with all original checkpoints and splits frozen."""
from pathlib import Path
import importlib.util, json, sys
import numpy as np
import torch

out = Path(__file__).resolve().parent
def load(n):
    path = next(out.parent.glob(f'transfer{n}_*/experiment.py'))
    spec = importlib.util.spec_from_file_location(f'exp{n}', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

gate = load(156)
core = gate.core
device = torch.device("cuda")
torch.set_num_threads(3)
rows = core.manifest(gate.replay.blend.FAMILY_ROOT)
def split(role):
    rows_ = [r for r in rows if r['role']==role]
    assert len(rows_)==400 and all(r['path'].startswith('dataset-new/dataset/train/') for r in rows_)
    return rows_
def save(name, results):
    (out/(name+'.json')).write_text(json.dumps(results,indent=2,default=float)+'\n')

def fusion():
    a,b,_,_=gate.setup(device)
    cal=split('calibrate')
    data=gate.collect(cal,gate.MAIN,a,b,device)
    cuts={}
    for w in (.2,.5):
        views={k:(1-w)*x+w*y for k,(x,y,_) in data.items()}
        cuts[w]=core.calibrate_profiles([r['label'] for r in cal],views)[0]['primary']
    save('fixed_thresholds',cuts)
    test=gate.replay.geometry.load_reference()
    x,y,_=gate.collect(test,('native',),a,b,device)['native']
    results={w:core.metrics([r['label'] for r in test],(1-w)*x+w*y,t) for w,t in cuts.items()}
    core.write_csv(out/'fixed_scores.csv',[dict(image_id=r['image_id'],main=float(u),specialist=float(v)) for r,u,v in zip(test,x,y,strict=True)])
    print(results)
    save('fusion',results)

@torch.inference_mode()
def sweep(arm):
    ema=arm in ('full','rgb_only','early_downsample')
    m=load((266 if arm=='rgb_only' else 265) if ema else 264)
    root=m.HERE/'protocol'
    folder=root/arm
    if ema: folder=folder/'average'
    lock=json.loads((folder/'lock.json').read_text())
    ckpt=folder/'average.pt' if ema else root/lock['checkpoint']
    assert core.digest(ckpt)==lock['weights_sha256' if ema else 'checkpoint_sha256']
    model=m.build(arm)
    state=torch.load(ckpt,weights_only=True,map_location='cpu')
    model.load_state_dict(state if ema else state['weights'])
    model.to(device).eval()
    review=split('review')
    quadrants=torch.as_tensor(gate.replay.shared.gap.QUADRANTS,device=device)
    report={}
    scores=[dict(image_id=r['image_id']) for r in review]
    for size,q in [(512,None)]+[(512,q) for q in [95,85,75,65,50]]+[(round(512*s/100),q) for q in [None,75] for s in [90,80,70,60,50]]:
        values=[]
        dataset=gate.diagnostic.Samples(review,size,q)
        for batch in core.loader(dataset,workers=4,batch=10):
            x=batch.to(device)
            p=model(x).float().softmax(1)[:,1]
            if ema:
                part=model(x[:,quadrants].flatten(0,1)).float().softmax(1)[:,1].reshape(len(x),4)
                p=.5*(p+part.mean(1))
            values.extend(p.cpu().tolist())
        key=f'{size}-{q}'
        for r,v in zip(scores,values,strict=True): r[key]=v
        report[key]=core.metrics([r['label'] for r in review],np.asarray(values),lock['threshold'])
        print(key,report[key],flush=True)
        if ema and key=='512-None':
            assert report[key]['accuracy']==json.loads((folder/'review.json').read_text())['native']['accuracy']
    core.write_csv(out/(arm+'.csv'),scores)
    save(arm,report)

if __name__=='__main__':
    if sys.argv[1]=='fusion': fusion()
    else: sweep(sys.argv[1])
