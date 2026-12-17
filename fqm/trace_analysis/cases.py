"""Recompute descriptive error statistics and render a deterministic case grid."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
root=out.parents[1]
def read(path,key):
    data={r['image_id']:float(r[key]) for r in csv.DictReader(open(path))}
    assert len(data)==1000
    return data
y=read(root/'fqm/submissions/exp-new-id-mapped-20261125.csv','label')
groups=[[],[],[],[]]
prev=None
for n in [136,156,241]:
    folder=next(out.parent.glob(f'transfer{n}_*/protocol'))
    m=json.loads((folder/'test_results.json').read_text())
    if n==136: m=m['rank_quadrant']
    t=m['threshold']
    s=read(folder/('rank_quadrant_scores.csv' if n==136 else 'test_scores.csv'),'score')
    correct={i:(s[i]>=t)==y[i] for i in y}
    assert sum(correct.values())==round(m['accuracy']*1000)
    if prev:
        print(n,[[sum(y[i]==c and correct[i]==ok and prev[i]!=ok for i in y) for ok in [True,False]] for c in (0,1)])
    prev=correct
def image(i):
    return Image.open(root/'dataset-new/dataset/test'/i).convert('RGB')
def stats(i):
    g=np.asarray(image(i),dtype=np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    lap=np.abs(4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]).mean()/255
    dx=np.abs(np.diff(g,axis=1))
    a,b=dx[:,::2].mean(),dx[:,1::2].mean()
    border=np.arange(1,g.shape[1])%8==0
    return lap,max(a,b)/(min(a,b)+1e-6),dx[:,border].mean()/(dx[:,~border].mean()+1e-6)
with (out/'cases.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['image_id','label','prediction','score','sharpness','parity','grid'])
    values={}
    for i in y:
        values[i]=stats(i)
        groups[int(y[i])+2*int(not correct[i])].append(i)
        writer.writerow([i,int(y[i]),int(s[i]>=t),s[i],*values[i]])
for c in (0,1):
    print('class median',c,np.median([values[i] for i in y if y[i]==c],axis=0))
fig,axes=plt.subplots(2,4,figsize=(7.1,3.14))
for k,(ids,title) in enumerate(zip(groups,['Real → real','Generated → generated','Real → generated','Generated → real'])):
    ids.sort(key=lambda i:(abs(s[i]-t),i))
    print(title,len(ids),np.median([values[i] for i in ids],axis=0))
    for j,i in enumerate([ids[(len(ids)-1)//2],ids[-1]]):
        print(i,s[i])
        ax=axes[j,k]
        im=image(i)
        im.thumbnail((480,480))
        ax.imshow(im)
        ax.set_axis_off()
        if not j: ax.set_title(title,fontsize=8.5,fontweight='bold',color='#167360' if k<2 else '#ac4729',pad=4)
        ax.text(.5,-.035,f'{s[i]:.4f}',fontsize=8,transform=ax.transAxes,ha='center',va='top')
fig.subplots_adjust(left=.01,right=.99,bottom=.06,top=.92,wspace=.02,hspace=.18)
fig.savefig(root/'paper/en/fig/cases.pdf',dpi=300)
fig.savefig(out/'cases.png',dpi=130)
