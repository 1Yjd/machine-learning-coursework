"""Rebuild the route-2 diagnostic figure and dataset-level summary from its CSV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ORDER = ["etth1","etth2","ettm1","ettm2","electricity","traffic","weather","exchange_rate","ili"]
NAMES = ["ETTh1","ETTh2","ETTm1","ETTm2","Electricity*","Traffic*","Weather","Exchange","ILI"]


def render(route):
    for font in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei"]:
        if font in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = font
            break
    else:
        raise RuntimeError("Install Noto Sans CJK or a supported Chinese font before rendering.")
    raw = pd.read_csv(route/"results/lead_summary.csv")
    grouped = raw.groupby(["dataset","feature"], as_index=False).agg(
        sync_train=("sync_train","mean"), sync_val=("sync_val","mean"),
        rank4_train=("rank4_train","mean"), rank4_val=("rank4_val","mean"),
        rank4_null=("rank4_null","mean"), gain=("peer_gain_pct","mean"),
        gain_train=("peer_train_gain_pct","mean"), gain_latest=("latest_gain_pct","mean"),
        gain_stale=("stale_gain_pct","mean"), harm_frac=("worsened_fraction","mean"),
        positive_cells=("peer_gain_pct",lambda s:int((s>0).sum())))
    grouped.to_csv(route/"results/dataset_summary.csv",index=False)
    err = grouped[grouped.feature=="realized_error"].set_index("dataset").loc[ORDER]
    diff = grouped[grouped.feature=="first_difference"].set_index("dataset").loc[ORDER]
    y = np.arange(len(ORDER))
    fig, (ax, bx) = plt.subplots(1,2,figsize=(11.8,6.4),sharey=True,gridspec_kw={"width_ratios":[1,1.25]})
    fig.subplots_adjust(left=.13,right=.965,bottom=.205,top=.80,wspace=.16)
    fig.text(.05,.93,"误差会一起变，过去的同伴信号却很少改善验证预测",fontsize=19,fontweight="bold")
    fig.text(.05,.873,"9 个数据集 · 每集 4 个预测长度 × 3 个提前步 · 每格等权",fontsize=11,color="#465663")
    for a in (ax,bx):
        a.spines[["top","left","right"]].set_visible(False)
        a.spines["bottom"].set_color("#bac6c8")
        a.tick_params(axis="both",length=0,pad=5)
        a.grid(axis="x",color="#dce4e4",lw=.7)
        a.set_axisbelow(True)
    ax.barh(y,err.sync_val,height=.53,color="#446f88")
    for i,v in enumerate(err.sync_val):
        ax.text(v+.013,i,f"{v:.2f}",va="center",fontsize=9)
    ax.set_xlim(0,.67)
    ax.set_xticks([0,.2,.4,.6])
    ax.set_yticks(y,NAMES)
    ax.invert_yaxis()
    ax.set_title("验证集同期误差的平均绝对相关",loc="left",fontsize=12,pad=14)
    bx.axvline(0,color="#53636b",lw=1)
    for i,(a,b) in enumerate(zip(err.gain,diff.gain)):
        bx.plot([a,b],[i,i],color="#acbbbe",lw=1.3)
    bx.scatter(err.gain,y,s=54,color="#0a7165",label="已兑现的历史预测误差",zorder=3)
    bx.scatter(diff.gain,y,s=46,color="#b56233",marker="D",label="历史观测的一阶差分",zorder=4)
    bx.set_xlim(-10,8)
    bx.set_xticks([-10,-5,0,5])
    bx.set_xlabel("相对自身历史探针的验证 MSE 降幅（%）")
    bx.set_title("加入训练段选定的一个同伴",loc="left",fontsize=12,pad=14)
    bx.legend(loc="lower left",bbox_to_anchor=(-.01,-.31),frameon=False,ncol=1,fontsize=9)
    fig.text(.05,.095,"* Electricity、Traffic 各抽取 64 个固定通道。",fontsize=9,color="#465663")
    fig.text(.05,.053,"右图负值表示加入同伴后误差上升。对照均含目标自身的四个历史特征。",fontsize=9,color="#465663")
    out = route/"figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out/"01_同步相关与可预测增益.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route",type=Path,required=True)
    render(parser.parse_args().route)

