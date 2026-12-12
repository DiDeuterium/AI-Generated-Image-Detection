"""Run with Python and Matplotlib. Read quartiles directly from Table 1."""
import re
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.ticker import FormatStrFormatter

out = Path(__file__).resolve().parent
source = (out.parent / "sections/method/pixel_statistics.tex").read_text()
rows = {}
for key in ("Sharpness", "Parity ratio", "Grid ratio"):
    line, = [s for s in source.splitlines() if s.startswith(key + " & ")]
    rows[key] = [tuple(map(float,t)) for t in re.findall(r"([\d.]+) \[([\d.]+), ([\d.]+)\]",line)]
    assert len(rows[key]) == 4
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8, "pdf.fonttype":42,
                     "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False})
ink, muted = "#132C46", "#455B6C"
colors = ["#14649B", "#C75815"]
fig, axes = plt.subplots(1,3, figsize=(8.45,2.35))
fig.subplots_adjust(left=.084,right=.924,bottom=.246,top=.792,wspace=.57)
specs = [
    ("(a)  Sharpness",(-.002,.081),[0,.02,.04,.06,.08]),
    ("(b)  Odd/even ratio",(.993,1.164),[1,1.04,1.08,1.12,1.16]),
    ("(c)  8-pixel grid ratio",(.964,1.10),[.97,1,1.03,1.06,1.09])]
for i,(ax,values,(title,lim,ticks)) in enumerate(zip(axes,rows.values(),specs)):
    ax.set(xlim=lim,ylim=(-.57,4.07),xticks=ticks,yticks=[])
    ax.set_title(title,loc="left",pad=8,color=ink,fontsize=9.4,weight="bold")
    ax.text(1.31,1.071,"Median",ha="right",transform=ax.transAxes,fontsize=7.2,color=muted)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x",length=0,labelsize=7.1,colors=muted,pad=3)
    ax.axhspan(-.57,1.75,xmin=-.02,xmax=1.34,color="#F2F6FA",lw=0,clip_on=False)
    ax.grid(axis="x",color="#DCE4EB",lw=.6)
    if i: ax.axvline(1,ls=(0,(3,2)),lw=1,color="#758599")
    for k,((m,lo,hi),y) in enumerate(zip(values,[3.42,2.52,.98,.08])):
        assert lim[0] <= lo <= m <= hi <= lim[1]
        c=colors[k%2]
        ax.hlines(y,lo,hi,color=c,lw=1.6,zorder=3)
        ax.vlines([lo,hi],y-.13,y+.13,color=c,lw=1,zorder=3)
        ax.plot(m,y,marker=["o","D"][k%2],ms=6 if k%2==0 else 5.4,mec="white",mew=.7,color=c,zorder=4)
        ax.text(1.31,y,f"{m:.4f}",transform=ax.get_yaxis_transform(),ha="right",va="center",color=c)
    if not i:
        for y,label in [(2.97,"Train"),(.53,"Test")]:
            ax.text(-.093,y,label,transform=ax.get_yaxis_transform(),va="center",ha="right",color=ink,weight="bold",fontsize=8.6)
handles=[Line2D([],[],color=c,marker=m,ls="none",ms=5.5) for c,m in zip(colors,"oD")]
handles += [Line2D([],[],color=muted,lw=1.4,marker="|",ms=6), Line2D([],[],color="#758599",ls="--")]
fig.legend(handles,["Real","Generated","25th–75th percentile","Ratio = 1"],handler_map={handles[2]: HandlerLine2D(numpoints=2)},ncol=4,loc="lower center",frameon=False,labelcolor=ink,handletextpad=.6,columnspacing=2.1,bbox_to_anchor=(.5,-.014))
for ext in ("pdf","svg","png"):
    fig.savefig(out/("figure2."+ext),dpi=200,facecolor="white")
