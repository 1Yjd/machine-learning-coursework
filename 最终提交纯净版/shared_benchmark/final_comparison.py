"""Summarize the five submitted forecasts from measured standard-test results."""
from pathlib import Path
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

SHARED=Path(__file__).resolve().parent
ROOT=SHARED.parent
NAMES={"etth1":"ETTh1","etth2":"ETTh2","ettm1":"ETTm1","ettm2":"ETTm2",
       "electricity":"Electricity","traffic":"Traffic","weather":"Weather",
       "exchange_rate":"Exchange-Rate","ili":"ILI"}
METHODS={"v0_DLinear":"DLinear","rolling_calibration":"Rolling correction",
         "route1_final":"Route 1","route2_final":"Route 2","route3_final":"Route 3"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    index={(r["dataset"],int(r["horizon"])):r for r in rows}
    assert len(index)==len(rows)==36
    return index


def locations(i):
    r,=ROOT.glob(f"0{i}_*")
    return r


def tables():
    raw={"v0_DLinear":read(SHARED/"v0_DLinear/final_results_36settings.csv"),
         "rolling_calibration":read(locations(0)/"DLinear-ETTh1/structured_forecast/标准测试逐项结果.csv")}
    raw.update({f"route{i}_final":read(locations(i)/"results/final_results_36settings.csv") for i in (1,2,3)})
    assert all(set(t)==set(raw["v0_DLinear"]) for t in raw.values())
    data=[]
    for dataset in NAMES:
        for case in sorted(k for k in raw["v0_DLinear"] if k[0]==dataset):
            h=case[1]
            ref=raw["v0_DLinear"][case]
            out={"dataset":dataset,"horizon":h,"lookback":int(ref["test_lookback"]),"seed":2021}
            for name in METHODS:
                r=raw[name][case]
                for m in ("MSE","MAE"):
                    v=float(r["new_"+m.lower()] if name=="rolling_calibration" else r["test_"+m])
                    out[f"{name}_{m}"]=v
                    out[f"{name}_{m}_gain_pct"]=100*(1-v/float(ref["test_"+m]))
            data.append(out)
    with (SHARED/"final_comparison_36settings.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    return data


def heat(ax,matrix,labels,columns,title,limit=None):
    if limit is None:
        limit=max(1.,float(np.abs(matrix).max()))
    img=ax.imshow(matrix,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),cmap="BrBG",aspect="auto")
    for y,x in np.ndindex(matrix.shape):
        v=matrix[y,x]
        ax.text(x,y,f"{v:+.2f}",ha="center",va="center",fontsize=9,
                color="white" if abs(v)/limit>.68 else "#172b30")
    ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(len(columns)),xticklabels=columns,title=title)
    return img


def render(rows):
    keys=list(METHODS)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True,gridspec_kw={"width_ratios":[1,1.25]})
    ys=np.arange(len(keys))
    for j,(metric,color) in enumerate((("MSE","#226b7a"),("MAE","#bb783c"))):
        values=[mean(d[f"{k}_{metric}_gain_pct"] for d in rows) for k in keys]
        axes[0].barh(ys+(j-.5)*.31,values,height=.30,color=color,label=metric)
    axes[0].set(yticks=ys,yticklabels=list(METHODS.values()),xlabel="Mean relative error reduction (%)",
                title="36 standard settings")
    axes[0].axvline(0,color="#506469",lw=.7)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False)
    axes[0].grid(axis="x",alpha=.18)
    matrix=np.array([[mean(r[f"{key}_MSE_gain_pct"] for r in rows if r["dataset"]==d) for key in keys[1:]]
                     for d in NAMES])
    img=heat(axes[1],matrix,list(NAMES.values()),list(METHODS.values())[1:],"MSE reduction by dataset")
    fig.colorbar(img,ax=axes[1],fraction=.05,label="% vs DLinear")
    fig.suptitle("Final forecasts  |  Standard test",fontsize=15,fontweight="bold")
    fig.savefig(SHARED/"final_comparison_36settings.png",dpi=205)
    plt.close(fig)
    for i in (1,2,3):
        name=f"route{i}_final"
        fig,axes=plt.subplots(1,2,figsize=(11.7,5.4),constrained_layout=True)
        for ax,m in zip(axes,("MSE","MAE")):
            values=np.array([[r[f"{name}_{m}_gain_pct"] for r in rows if r["dataset"]==d] for d in NAMES])
            z=heat(ax,values,list(NAMES.values()),["96","192","336","720"],f"{m} reduction (%)")
            ax.set_xlabel("Forecast steps (ILI: 24 / 36 / 48 / 60)")
            fig.colorbar(z,ax=ax,fraction=.046)
        fig.suptitle(f"Route {i}  |  Final model on the standard test",fontsize=15,fontweight="bold")
        p=locations(i)/"figures/final_results.png"
        p.parent.mkdir(exist_ok=True)
        fig.savefig(p,dpi=205)
        plt.close(fig)


if __name__=="__main__":
    render(tables())
