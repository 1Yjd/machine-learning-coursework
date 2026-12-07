"""Render project figures from Stage 3 sealed results."""
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from stage3_report import ROOT, SHARED, ROUTES, NAMES

COLORS=("#697b89","#246b78","#c57a26","#6e58a5")


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def graph_progress(route,results):
    names=list(NAMES)
    figure,axes=plt.subplots(1,3,figsize=(15.3,5.0),constrained_layout=True,
                            gridspec_kw={"width_ratios":[1,1.05,1.25]})
    for phase,ax in zip(("validation","test"),axes[:2]):
        for i,v in enumerate(("v0","v1","v2","v3")):
            vals=[mean(float(r[f"{v}_{phase}_MSE_gain_pct"]) for r in results if r["dataset"]==name) for name in names]
            ax.barh(np.arange(9)+(i-1.5)*.18,vals,height=.17,color=COLORS[i],label=v)
        ax.axvline(0,color="#555",linewidth=.7)
        ax.set(yticks=np.arange(9),yticklabels=[NAMES[n] for n in names],
               xlabel="Mean paired MSE gain vs v0 (%)",title=phase.title())
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.16)
    axes[0].legend(loc="best",frameon=False,fontsize=9,ncol=2)
    table=np.array([[float(row["v3_test_MSE_gain_pct"]) for row in sorted(
        (r for r in results if r["dataset"]==name),key=lambda r:int(r["horizon"]))] for name in names])
    vmax=max(5.0,np.max(np.abs(table)))
    ax=axes[2]
    img=ax.imshow(table,norm=TwoSlopeNorm(vcenter=0,vmin=-vmax,vmax=vmax),cmap="BrBG",
                  aspect="auto",interpolation="nearest")
    for y in range(9):
        for x in range(4):
            v=table[y,x]
            ax.text(x,y,f"{v:+.1f}",ha="center",va="center",fontsize=8.5,
                    color="white" if abs(v)>.57*vmax else "#222")
    ax.set(yticks=range(9),yticklabels=[NAMES[n] for n in names],xticks=range(4),
           xticklabels=["96","192","336","720"],xlabel="Horizon (ILI: 24, 36, 48, 60)",
           title="v3 locked test, by configuration")
    figure.colorbar(img,ax=ax,fraction=.06,label="MSE gain (%)")
    figure.suptitle(f"Route {route.name[:2]}  ·  DLinear research progression",fontsize=15,fontweight="bold")
    figure.savefig(route/"figures"/"03_version_progression.png",dpi=190)
    plt.close(figure)


def graph_controls(route,index,routes_summary):
    table=records(route/"results"/"ablation_results.csv")
    if index<3:
        groups=("k32","energy","static","single_scale") if index==1 else ("zero_shift","self_only","unprotected")
        cases=sorted({(r["dataset"],int(r["horizon"])) for r in table})
        fig,axes=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
        for phase,ax in zip(("validation","test"),axes):
            for i,case in enumerate(cases):
                y=[next(float(r[phase+"_relative_MSE_gain_pct"]) for r in table
                        if (r["dataset"],int(r["horizon"]))==case and r["variant"]==v) for v in groups]
                ax.scatter(np.arange(len(groups))+(i-(len(cases)-1)*.5)*.07,y,s=46,
                           marker=("o","s","^","D","P","v")[i],label=f"{NAMES[case[0]]} / {case[1]}")
            ax.axhline(0,color="#666",linestyle="--",linewidth=.7)
            ax.set(xticks=range(len(groups)),xticklabels=[g.replace("_"," ") for g in groups],
                   ylabel="Ablation MSE gain vs full v3 (%)",title=phase.title())
            ax.grid(axis="y",alpha=.19)
        axes[0].legend(loc="best",fontsize=8.5,ncol=2,frameon=False)
        fig.suptitle(f"Route {index}  ·  paired component ablations",fontsize=15,fontweight="bold")
    else:
        table=records(route/"results"/"orthogonal_matrix.csv")
        fig,axes=plt.subplots(1,2,figsize=(11.2,4.9),constrained_layout=True)
        for phase,ax in zip(("validation","test"),axes):
            rows=[r for r in table if r["phase"]==phase]
            m=np.array([[mean(float(r["MSE_v0_mse"]) for r in rows),mean(float(r["MSE_v0_structured"]) for r in rows)],
                        [mean(float(r["MSE_abal_mse"]) for r in rows),mean(float(r["MSE_abal_structured"]) for r in rows)]])
            ax.imshow(m,cmap="Blues_r",vmin=.36,vmax=.66,interpolation="nearest")
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,f"{m[i,j]:.5f}",ha="center",va="center",fontsize=15,color="#17242f")
            inter=routes_summary["orthogonal"][phase]["MSE_interaction_gain_pct"]
            ax.set(title=f"{phase.title()} · interaction {inter:+.2f}%",
                   xticks=[0,1],yticks=[0,1],xticklabels=["MSE","MSE + FFT/difference"],
                   yticklabels=["DLinear","A_bal"])
        fig.suptitle("Route 3  ·  architecture × loss, 36 matched cases",fontsize=14,fontweight="bold")
    fig.savefig(route/"figures"/"03_orthogonal_controls.png",dpi=190)
    plt.close(fig)


def global_figure(rows):
    fig,ax=plt.subplots(figsize=(10.5,6.1),constrained_layout=True)
    ys=np.arange(len(rows))
    for i,(metric,color) in enumerate((("MSE",COLORS[1]),("MAE",COLORS[2]))):
        values=[float(row[f"{metric}_relative_gain_pct"]) for row in rows]
        ax.barh(ys+(i-.5)*.32,values,height=.31,color=color,label=metric)
    ax.set(yticks=ys,yticklabels=["Archived DLinear" if i==0 else "Rolling calibration" if i==1
           else f"Route {(i-2)//3+1} v{(i-2)%3+1}" for i in range(len(rows))],
           xlabel="Mean relative gain over 36 standard-test configurations (%)",
           title="Locked test  ·  relative to archived DLinear")
    ax.axvline(0,color="#666",linewidth=.8)
    ax.grid(axis="x",alpha=.15)
    ax.invert_yaxis()
    ax.legend(loc="best",frameon=False)
    fig.savefig(SHARED/"stage3_global_comparison.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    summary=json.loads((SHARED/"stage3_final_summary.json").read_text(encoding="utf-8"))
    for i,route in enumerate(ROUTES,1):
        graph_progress(route,records(route/"results"/"version_progression_36settings.csv"))
        graph_controls(route,i,summary)
    global_figure(summary["global"])
