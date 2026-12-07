"""Render measured mechanism checks and pre-registered validation forecast curves."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT/"results", ROOT/"figures"
TEAL, ORANGE, BLUE, GRAY = "#00776E", "#A54800", "#185D91", "#626975"


def read(name):
    with (RES/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def label(ax, tag, title):
    ax.set_title(tag+"   "+title,loc="left",fontweight="bold",fontsize=12,pad=9)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#DCE3E7",lw=.7)
    ax.set_axisbelow(True)


def save(fig,name):
    fig.savefig(OUT/name,dpi=190,facecolor="white")
    plt.close(fig)


def mechanisms():
    syn = read("stage3_synthetic_lag_probe.csv")
    scale = read("stage3_cpu_scaling.csv")
    fig,axes = plt.subplots(1,3,figsize=(12.2,3.7),layout="constrained")
    for ax,signal,title,tag in zip(axes[:2],("known_source_lag_6","shared_cycle_independent_noise"),
                                  ("Known peer lag","Shared cycle, independent noise"),("A","B")):
        groups = {(int(r["seed"]),r["view"]):float(r["mse"]) for r in syn if r["signal"]==signal}
        for seed in sorted({k[0] for k in groups}):
            y = [groups[seed,m] for m in ("zero_shift","full")]
            ax.plot([0,1],y,lw=1,color="#899299",alpha=.8)
            ax.scatter([0,1],y,s=27,color=[GRAY,TEAL],zorder=3)
        ax.set(xticks=[0,1],xticklabels=["Zero shift","Lag views"],xlim=(-.3,1.3),ylabel="Held-out MSE")
        ax.set_ylim(0,max(groups.values())*1.15)
        label(ax,tag,title)
    ax = axes[2]
    c = [int(r["channels"]) for r in scale]
    mib = [float(r["saved_unique_bytes"])/2**20 for r in scale]
    ax.plot(c,mib,"o-",color=BLUE,lw=1.6)
    for x,y in zip(c,mib):
        if x in (321,862):
            ax.annotate(f"{y:.2f}",(x,y),xytext=(-10,7),textcoords="offset points",fontsize=9)
    ax.set(xlabel="Channels",ylabel="Autograd saved storage (MiB)",xlim=(-10,920),ylim=(0,14))
    label(ax,"C","CPU training storage")
    save(fig,"03_mechanism_checks.png")


def failure():
    rows = read("stage3_validation_exchange_failure_curve.csv")
    cases = read("stage3_validation_cases_preregistered.csv")
    case = next(r for r in cases if r["dataset"]=="exchange_rate" and r["H"]=="336")
    fig, ax = plt.subplots(2,1,figsize=(11.2,6.0),layout="constrained",
                           gridspec_kw={"height_ratios":[2.5,1.0]},sharex=True)
    step = np.array([int(r["relative_step"]) for r in rows])
    data = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    ax[0].plot(step,data("actual"),color="#232D32",lw=1.45,label="Observed")
    ax[0].plot(step,data("v2"),color=ORANGE,lw=1.35,ls="--",label="v2")
    ax[0].plot(step,data("v3"),color=TEAL,lw=1.3,label="v3")
    sampling=(step>0)&((step-1)%16==0)
    ax[0].plot(step[sampling],data("v0")[sampling],color=BLUE,ls="none",marker="o",
               markersize=3.5,markerfacecolor="none",label="DLinear anchor (every 16th step)")
    for a in ax:
        a.axvline(.5,ls="--",color=GRAY,lw=.9)
    ax[0].set_ylabel("Train-standardized value")
    ax[0].legend(ncols=4,frameon=False,loc="best",fontsize=9)
    label(ax[0],"A",f"Exchange-Rate / 336   ·   channel {case['channel_name']}   ·   origin {case['first_target_date'].split()[0]}")
    cap = data("gate")*data("scale")
    ax[1].fill_between(step,-cap,cap,color="#B4D9D2",label="Allowed ± gate × scale")
    ax[1].plot(step,data("correction"),lw=1.2,color=TEAL,label="Applied correction")
    ax[1].plot(step,data("v3_stale_peers")-data("v0"),lw=1,ls=":",color=ORANGE,label="Correction with peers delayed by 2H")
    ax[1].axhline(0,color="#5C646C",lw=.6)
    ax[1].legend(ncols=3,frameon=False,loc="best",fontsize=8)
    ax[1].set(xlabel="Time steps relative to forecast origin (first forecast = 1)",ylabel="Standardized units")
    label(ax[1],"B","Correction size and same-target peer intervention")
    save(fig,"03_validation_failure_case.png")


def gpu_scaling():
    observed=read("gpu_scaling.csv")
    fig,ax=plt.subplots(2,2,figsize=(9.6,6.3),sharex=True,layout="constrained")
    for column,(key,unit) in enumerate((("latency_p50_ms","Latency (ms)"),("allocated_peak_mib","Allocated peak (MiB)"))):
        for row,batch in enumerate((1,8)):
            a=ax[row,column]
            for version,col,marker,linestyle in (("v0",BLUE,"s","--"),("v3",TEAL,"o","-")):
                points=sorted([r for r in observed if int(r["batch"])==batch and r["version"]==version],key=lambda r:int(r["channels"]))
                x=np.array([int(r["channels"]) for r in points])
                y=np.array([float(r[key]) for r in points])
                assert len(x)==4
                a.plot(x,y,marker=marker,ls=linestyle,lw=1.3,color=col,label=version)
                if key=="latency_p50_ms":
                    high=np.array([float(r["latency_p95_ms"]) for r in points])
                    a.vlines(x,y,high,color=col,lw=.9,linestyle=linestyle)
                    a.scatter(x,high,color=col,marker="_",s=65,linewidths=1.2)
            label(a,"ABCD"[2*row+column],f"Batch {batch}   ·   "+("CUDA event P50 and P95" if column==0 else "PyTorch allocator"))
            a.set(ylabel=unit,ylim=(0,None),xscale="log",xticks=[7,21,321,862],xticklabels=["7","21","321","862"])
            a.xaxis.set_minor_locator(plt.NullLocator())
            a.legend(frameon=False,fontsize=8)
            if row==1:
                a.set_xlabel("Channels (log scale)")
    save(fig,"03_gpu_scaling.png")


if __name__=="__main__":
    with plt.rc_context({"font.size":10,"axes.labelsize":10,"savefig.facecolor":"white"}):
        OUT.mkdir(exist_ok=True)
        if "case" in sys.argv:
            failure()
        elif "scaling" in sys.argv:
            gpu_scaling()
        else:
            mechanisms()
