"""Build Figure 6 and the processing table from the same 400-image evaluations."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
paper = here.parents[1]/'paper/en'
names = ['full','rgb_only','early_downsample','ordinary','no_original']
labels = ['Main detector','RGB only','Early downsampling','Conventional','No native']
reports = [json.loads((here/(n+'.json')).read_text()) for n in names]
scales = [100,90,80,70,60,50]
sizes = [round(s*512/100) for s in scales]
quality = [None,95,85,75,65,50]
panels = [('(a) JPEG quality', ['Orig.',95,85,75,65,50], [(512,q) for q in quality]),
          ('(b) Resize scale (%)',scales,[(s,None) for s in sizes]),
          ('(c) Resize scale (%) + JPEG Q75',scales,[(s,75) for s in sizes])]
keys = list(dict.fromkeys(pair for _,_,pairs in panels for pair in pairs))
for d in reports:
    assert set(d)=={f'{s}-{q}' for s,q in keys}
    assert all(m['n']==400 for m in d.values()) and len({m['threshold'] for m in d.values()})==1
def row(s,q):
    return [100*d[f'{s}-{q}']['accuracy'] for d in reports]
fig,axes=plt.subplots(1,3,figsize=(7.1,1.94),sharey=True)
for ax,(title,ticks,pairs) in zip(axes,panels):
    for j,(label,color,marker) in enumerate(zip(labels,['#215996','#bc5116','#168172','#8353a6','#555963'],'o^sDv')):
        ax.plot(range(6),[row(*pair)[j] for pair in pairs],color=color,marker=marker,
                lw=1.55 if j==0 else 1.15,ms=3.5,markeredgewidth=.45,markeredgecolor='white',
                ls='--' if j>=3 else '-',label=label,zorder=8-j)
    ax.set_xticks(range(6),ticks)
    ax.set_xlim(-.32,5.26)
    ax.set_ylim(46,101)
    ax.set_yticks(range(50,101,10))
    ax.set_xlabel(title,fontsize=8,fontweight='bold',labelpad=3)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#d5dee5',lw=.5)
    ax.tick_params(length=0,labelsize=7,pad=2)
axes[0].set_ylabel('Accuracy (%)',fontsize=8)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=5,fontsize=7.5,columnspacing=1.1,handletextpad=.35)
fig.subplots_adjust(left=.068,right=.996,bottom=.205,top=.815,wspace=.095)
fig.savefig(paper/'fig/processing.pdf')
fig.savefig('/tmp/trace-sweep.png',dpi=155)
lines=[]
for i,(s,q) in enumerate(keys):
    if i in [1,6,11]: lines.append(r'\midrule')
    cells=[str(scales[sizes.index(s)]),str(s),str(q or '--')]+[f'{v:.2f}' for v in row(s,q)]
    lines.append(' & '.join(cells)+r' \\')
(paper/'sections/sweep_rows.tex').write_text('\n'.join(lines)+'\n')
