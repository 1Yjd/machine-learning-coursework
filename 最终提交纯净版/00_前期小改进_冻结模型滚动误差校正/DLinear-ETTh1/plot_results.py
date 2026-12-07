"""Render the course-report figures from measured results and saved checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "phase_calibration"
OUT = ROOT / "实验图表"
OUT.mkdir(exist_ok=True)
font = Path("C:/Windows/Fonts/msyh.ttc")
fonts = [font, *Path("/usr/share/fonts").rglob("NotoSansCJK*.ttc")]
selected = next((path for path in fonts if path.is_file()), None)
if selected:
    font_manager.fontManager.addfont(str(selected))
family = font_manager.FontProperties(fname=str(selected)).get_name() if selected else "DejaVu Sans"
plt.rcParams.update({"font.family":family,
                     "font.size":11, "axes.unicode_minus":False, "pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B6C3C6",
                     "text.color":"#1E353B","axes.labelcolor":"#304D54",
                     "xtick.color":"#435C62","ytick.color":"#435C62",
                     "savefig.facecolor":"white"})
TEAL, ORANGE, SLATE = "#107567","#C16B38","#536D85"
def canvas(title,subtitle):
    f=plt.figure(figsize=(10,6.2))
    f.text(.06,.935,title,fontsize=21,weight="bold")
    f.text(.06,.875,subtitle,fontsize=11.3,color="#536970")
    return f

def heatmap(g):
    f=canvas("哪些预测任务受益于误差校正？","相对原版 DLinear 的测试 MSE 降幅（%）   ·   9 个数据集，36 项设置")
    ax=f.add_axes([.19,.17,.73,.60])
    names={"etth1":"ETTh1","etth2":"ETTh2","ettm1":"ETTm1","ettm2":"ETTm2","electricity":"Electricity",
           "traffic":"Traffic","weather":"Weather","exchange_rate":"Exchange-Rate","ili":"ILI"}
    for row,name in enumerate(names):
        vals=g[g.dataset==name].sort_values("horizon")
        assert len(vals)==4
        for col,r in enumerate(vals.itertuples()):
            v=r.mse_gain
            color=("#EED1C0" if v<0 else "#F0F3F3" if v==0 else "#CDE9E2" if v<10 else "#65B5A4" if v<25 else TEAL)
            ax.add_patch(plt.Rectangle((col-.5,row-.5),1,1,color=color,ec="white",lw=2))
            text=f"{v:+.2f}" if v else "—"
            if name=="ili": text+=f"  ({r.horizon} 周)"
            ax.text(col,row,text,ha="center",va="center",color="white" if v>=25 else "#183F44",fontsize=11)
    ax.set(xlim=(-.5,3.5),ylim=(8.5,-.5),yticks=range(9),yticklabels=names.values(),
           xticks=range(4),xticklabels=["96 步","192 步","336 步","720 步"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    for s in ax.spines.values(): s.set_visible(False)
    f.text(.06,.092,"绿色为误差下降，橙色为误差上升，横线表示验证集选择保留原版。ILI 的预测跨度见格内括号。",fontsize=10)
    f.text(.06,.040,"各设置等权平均：MSE 下降 3.26%，MAE 下降 2.66%。9 项改善，7 项退化，20 项保留原版。",fontsize=10)
    return f

def ablation(x,levels):
    f=canvas("哪些校正策略降低了平均误差？","36 项设置等权平均，正值表示优于原版 DLinear")
    labels=["直接沿用近期误差","固定偏差","融合原始观测","仅用同周期误差","仅用近期误差","固定联合校正","验证集选择校正"]
    methods=["unit_recent","bias","level","phase","recent","joint","selected"]
    table={}
    for col in ("test_mse","test_mae"):
        def means(frame):
            p=frame.pivot(index=["dataset","horizon"],columns="method",values=col)
            return (100*(1-p.div(p.base,axis=0))).mean()
        m=means(x)
        m["level"]=means(levels)["selected"]
        table[col]=m[methods].values
    ax=f.add_axes([.23,.20,.67,.57])
    for offset,col,color,mark,label in [(-.13,"test_mse",TEAL,"o","MSE"),(.13,"test_mae",SLATE,"D","MAE")]:
        y=np.arange(len(labels))+offset
        v=table[col]
        ax.scatter(v,y,color=color,marker=mark,s=34,label=label,zorder=3)
        for a,b in zip(v,y):
            ax.annotate(f"{a:+.2f}",(a,b),xytext=(8,0),textcoords="offset points",va="center",fontsize=8,color=color)
    ax.axvline(0,color="#8A9EA0",lw=1)
    ax.set(yticks=range(7),yticklabels=labels,ylim=(6.55,-.6),xlim=(-42,11),xlabel="相对误差降幅（%）")
    ax.grid(axis="x",alpha=.17)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
    f.text(.06,.045,"近期误差直接按权重 1 加回，会放大误差。验证选择与固定联合方案的平均 MSE 降幅四舍五入后相同。",fontsize=10)
    return f

def seeds(x):
    more=pd.read_csv(DATA/"followup/results.csv")
    d=pd.concat([x.assign(seed=2021),more])
    p=d[(d.dataset=="exchange_rate")&(d.horizon==720)].pivot(index="seed",columns="method",values="test_mse")
    f=canvas("汇率 720 步预测：三个种子的 MSE 均下降","每行比较同一随机种子下的原版模型与校正模型，使用相同测试时段")
    ax=f.add_axes([.18,.22,.60,.54])
    for y,(seed,r) in enumerate(p.iterrows()):
        ax.hlines(y,r.selected,r.base,lw=2.5,color="#BDCBCD")
        for v,c,mark in [(r.base,SLATE,"s"),(r.selected,TEAL,"o")]:
            ax.scatter(v,y,s=80,color=c,marker=mark,zorder=3)
            ax.annotate(f"{v:.3f}",(v,y),xytext=(0,12),textcoords="offset points",ha="center",color=c)
        ax.text(1.10,y,f"下降 {100*(1-r.selected/r.base):.2f}%",transform=ax.get_yaxis_transform(),ha="left",va="center",color=TEAL)
    ax.set(xlim=(0,1.07),ylim=(2.65,-.72),yticks=range(3),yticklabels=[f"种子 {s}" for s in p.index],xlabel="测试 MSE（越低越好）")
    handles=[plt.Line2D([],[],marker=m,color=c,linestyle="",label=t) for m,c,t in [("o",TEAL,"误差校正"),("s",SLATE,"原版 DLinear")]]
    ax.legend(handles=handles,ncol=2,loc="lower left",bbox_to_anchor=(0,1.02),frameon=False)
    ax.grid(axis="x",alpha=.18)
    f.text(.06,.06,"该设置是首轮实验中提升最大的一项。三个种子用于检验初始化差异，测试时段均未改变。",fontsize=10)
    return f

def trace():
    import torch
    from replay_calibration import correct_current
    from run_main_table import Model,settings,OUT as CHECKPOINTS,REPO
    name,h="exchange_rate",720
    c=next(c for c in settings(name) if c.pred_len==h)
    frame=pd.read_csv(REPO/"dataset"/c.file)
    v=frame.iloc[:,1:].values
    ntrain=int(len(v)*.7)
    t=len(v)-int(len(v)*.2)
    series=torch.from_numpy(((v-v[:ntrain].mean(0))/v[:ntrain].std(0)).astype("float32"))
    model=Model(c).eval()
    model.load_state_dict(torch.load(CHECKPOINTS/f"{name}_{h}"/"checkpoint.pth",weights_only=True,map_location="cpu"))
    state=torch.load(DATA/f"{name}_{h}.pt",weights_only=True,map_location="cpu")
    back=h-1+max(state["width"],3*state["period"])
    with torch.inference_mode():
        ix=torch.arange(t-back,t+1)
        raw=torch.cat([model(series[group[:,None]+torch.arange(-c.seq_len,0)]) for group in ix.split(64)])
        corrected=correct_current(raw[-1],series[:t],raw[:-1],state)[:,0].numpy()
    # Return to the original units of the first CSV channel.
    scale=v[:ntrain,0].std()
    center=v[:ntrain,0].mean()
    baseline=raw[-1,:,0].numpy()*scale+center
    corrected=corrected*scale+center
    f=canvas("一次真实发报：未来 720 步的预测曲线","Exchange-Rate 测试集首个预测起点   ·   原始数据第一个变量（列名 0）   ·   种子 2021")
    ax=f.add_axes([.115,.20,.83,.56])
    axis=np.arange(1,h+1)
    ax.plot(np.arange(-119,1),v[t-120:t,0],color="#7B858A",lw=1.35,label="已知历史")
    ax.plot(axis,v[t:t+h,0],color="#202F38",lw=1.5,label="实际观测",zorder=3)
    ax.plot(axis,baseline,color=ORANGE,lw=1.0,ls="--",label="原版预测")
    ax.plot(axis,corrected,color=TEAL,lw=1.1,label="校正预测")
    ax.axvline(0,lw=.9,color="#718489",ls=":")
    ax.set(xlabel="相对预测步数（0 为最后一个已知观测）",ylabel="汇率序列值（原始尺度）",xlim=(-120,720))
    ax.legend(ncol=4,loc="lower left",bbox_to_anchor=(0,1.02),frameon=False)
    ax.grid(axis="y",alpha=.16)
    f.text(.06,.06,"按时间顺序取第一个测试窗口，仅展示一个变量；图中两条预测曲线都在同一时刻生成。",fontsize=10)
    return f

if __name__=="__main__":
    x=pd.read_csv(DATA/"results.csv")
    g=pd.read_csv(DATA/"relative_gains.csv")
    levels=pd.read_csv(DATA/"level_control/results.csv")
    assert len(g)==36
    for name,fig in [("01_提升全景",heatmap(g)),("02_方法消融",ablation(x,levels)),("03_多种子验证",seeds(x)),("04_预测曲线",trace())]:
        fig.savefig(OUT/(name+".png"),dpi=300)
        plt.close(fig)
