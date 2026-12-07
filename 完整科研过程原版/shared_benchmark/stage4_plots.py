"""Plot Stage 4 progression and the validation gates used by the final policies."""
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from stage4_report import ROOT, SHARED, ROUTES, NAMES, rows_for


def progression(route,i):
    data=rows_for(route/"results/version_progression_36settings.csv")
    versions=["v0","v1","v2","v3","v4"]
    colors=plt.cm.tab10(np.linspace(0,1,10))
    fig,ax=plt.subplots(1,3,figsize=(15.2,5.1),constrained_layout=True,
                        gridspec_kw={"width_ratios":[1,1,1.2]})
    for p,panel in zip(("validation","test"),ax):
        for index,(key,name) in enumerate(NAMES.items()):
            y=[mean(float(a[f"{v}_{p}_MSE_gain_pct"]) for a in data if a["dataset"]==key) for v in versions]
            panel.plot(versions,y,color=colors[index],marker=".",alpha=.76,label=name)
        y=[mean(float(a[f"{v}_{p}_MSE_gain_pct"]) for a in data) for v in versions]
        panel.plot(versions,y,color="#202c32",marker="o",label="36-case mean",linewidth=2.3)
        panel.axhline(0,color="#a1a7a7",linewidth=.7)
        panel.grid(axis="y",alpha=.2)
        panel.set(title=p.title(),ylabel="Mean paired MSE gain vs archived v0 (%)")
    ax[0].legend(loc="best",fontsize=7.5,frameon=False,ncol=2)
    table=np.array([[float(a["v4_test_MSE_gain_pct"]) for a in sorted(
        (r for r in data if r["dataset"]==key),key=lambda r:int(r["horizon"]))] for key in NAMES])
    extent=max(np.abs(table).max(),5)
    im=ax[2].imshow(table,cmap="BrBG",norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent),aspect="auto")
    for y in range(table.shape[0]):
        for x in range(table.shape[1]):
            v=table[y,x]
            ax[2].text(x,y,f"{v:+.1f}",ha="center",va="center",fontsize=8.5,
                       color="white" if abs(v)>extent*.55 else "#23282c")
    ax[2].set(yticks=np.arange(9),yticklabels=list(NAMES.values()),xticks=range(4),
              xticklabels=["96","192","336","720"],xlabel="Horizon (ILI: 24 / 36 / 48 / 60)",
              title="v4 locked test by configuration")
    fig.colorbar(im,ax=ax[2],fraction=.045,label="MSE gain (%)")
    fig.suptitle(f"Route {i}   |   Forecasting progression across five generations",fontsize=15,fontweight="bold")
    fig.savefig(route/"figures/03_version_progression.png",dpi=195)
    plt.close(fig)


def gates(route,i):
    rows=rows_for(route/"results/stage4_validation_gate_diagnostics.csv")
    datasets=list(NAMES)
    positions=[]
    labels=[]
    data=[]
    for j,d in enumerate(datasets):
        items=sorted((a for a in rows if a["dataset"]==d and a["seed"]=="2021"),key=lambda r:int(r["horizon"]))
        positions.extend(j*5+np.arange(len(items)))
        labels.append(j*5+1.5)
        data.extend(items)
    fig,ax=plt.subplots(figsize=(11.8,4.4),constrained_layout=True)
    if i==1:
        prior=np.zeros(len(data))
        for v,n,c in (("anchor_weight","DLinear","#80929c"),("temporal_weight","Temporal","#216b78"),
                      ("spectral_weight","Spectral","#c77b32")):
            values=[float(a[v]) for a in data]
            ax.bar(positions,values,bottom=prior,color=c,label=n,width=.83)
            prior+=values
        ax.set(ylabel="Frozen convex weight",ylim=(0,1.05),title="Route 1 | Certified time–frequency fusion")
        ax.legend(frameon=False,ncol=3,loc="upper center")
    elif i==2:
        values=[float(s["alpha"]) for s in data]
        ax.bar(positions,values,color="#216b78",width=.8)
        ax.set(ylabel="Certified global step gain",ylim=(0,1.05),title="Route 2 | Shrinkage of frozen lag corrections")
    else:
        arr=np.array([100*(1-float(r["joint_arm"])/float(r["mse_arm"])) for r in data])
        fitted=np.array([x["gate_status"]=="structured" for x in data])
        ax.bar(np.array(positions)[fitted],arr[fitted],color="#216b78",label="Joint objective selected",width=.83)
        ax.bar(np.array(positions)[~fitted],arr[~fitted],color="#a2acb3",label="Pure MSE selected",width=.83)
        ax.set(ylabel="Joint arm validation MSE gain (%)",title="Route 3 | Validation safety gate")
        ax.legend(frameon=False)
        ax.axhline(0,color="#555",linewidth=.7)
    ax.set(xticks=labels,xticklabels=[NAMES[d] for d in datasets])
    ax.tick_params(axis="x",labelrotation=17)
    ax.grid(axis="y",alpha=.18)
    fig.savefig(route/"figures/04_validation_gate.png",dpi=195)
    plt.close(fig)


def examples(route,i):
    from stage4_report import js
    p=route/"results/stage4_validation_examples.json"
    if not p.is_file():
        return
    rows=js(p)
    fig,ax=plt.subplots(1,len(rows),figsize=(12.7,4.1),constrained_layout=True)
    for a,row in zip(np.atleast_1d(ax),rows):
        n=len(row["history"])
        h=row["horizon"]
        a.plot(range(-n,0),row["history"],color="#86959c",label="Visible history")
        a.plot(range(h),row["observed"],color="#252a2d",label="Validation target")
        for k,c,style in (("v0","#537980",":"),("v3","#bf7d35","--"),("v4","#164970","-")):
            a.plot(range(h),row[k],color=c,label=k,linestyle=style)
        a.axvline(0,color="#999",linewidth=.7)
        a.grid(axis="y",alpha=.2)
        a.set(title=f"{NAMES[row['dataset']]} / {h}, channel {row['channel']}",
              xlabel="Steps from fixed validation origin",ylabel="Training-standardized value")
    ax[0].legend(frameon=False,loc="best",ncol=2)
    fig.suptitle(f"Route {i}   |   Fixed validation cases",fontsize=14,fontweight="bold")
    fig.savefig(route/"figures/04_validation_examples.png",dpi=195)
    plt.close(fig)


def global_figure():
    rows=rows_for(SHARED/"stage4_global_comparison.csv")
    names=["Archived DLinear","Rolling calibration"]+[f"Route {i} v{v}" for i in (1,2,3) for v in (1,2,3,4)]
    y=np.arange(len(rows))
    fig,ax=plt.subplots(figsize=(10.2,6.8),constrained_layout=True)
    for idx,(metric,color) in enumerate((("MSE","#216b78"),("MAE","#c77b32"))):
        x=[float(r[f"{metric}_relative_gain_pct"]) for r in rows]
        ax.barh(y+(idx-.5)*.32,x,height=.31,color=color,label=metric)
    ax.set(yticks=y,yticklabels=names,xlabel="Mean relative gain over 36 standard-test configurations (%)",
           title="Locked test performance relative to archived DLinear")
    ax.invert_yaxis()
    ax.axvline(0,color="#555",linewidth=.8)
    ax.grid(axis="x",alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(SHARED/"stage4_global_comparison.png",dpi=195)
    plt.close(fig)


if __name__=="__main__":
    for i,route in enumerate(ROUTES,1):
        progression(route,i)
        gates(route,i)
        examples(route,i)
    global_figure()
