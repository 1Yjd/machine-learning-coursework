"""Summarize paired results and plot the paper split alongside later ETT data."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from run_structured_forecast import RESULT

def paired(path):
    frame=pd.read_csv(path)
    key=["dataset","horizon"]
    raw=frame.query("method=='base'").set_index(key)
    old=frame.query("method=='previous'").set_index(key)
    new=frame.query("method==chosen").set_index(key)
    assert raw.index.is_unique and len(raw)==len(new)==len(old)
    results=new[["chosen"]].copy()
    for metric in ("mse","mae"):
        for tag,table in (("base",raw),("previous",old),("new",new)):
            results[tag+"_"+metric]=table[metric]
        results[metric+"_gain_vs_base"]=100*(1-new[metric]/raw[metric])
        results[metric+"_gain_vs_previous"]=100*(1-new[metric]/old[metric])
        results[metric+"_previous_gain"]=100*(1-old[metric]/raw[metric])
    return results

def plot(paper,later):
    font="C:/Windows/Fonts/msyh.ttc"
    from pathlib import Path
    options=[Path(font), *Path("/usr/share/fonts").rglob("NotoSansCJK*.ttc")]
    selected=next((p for p in options if p.is_file()),None)
    if selected: font_manager.fontManager.addfont(str(selected))
    family=font_manager.FontProperties(fname=str(selected)).get_name() if selected else "DejaVu Sans"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    f,(a,b)=plt.subplots(1,2,figsize=(11.4,6.3),gridspec_kw={"width_ratios":[1.22,1]})
    f.subplots_adjust(left=.14,right=.96,top=.78,bottom=.2,wspace=.46)
    labels={"exchange_rate":"Exchange-Rate","electricity":"Electricity","weather":"Weather","ili":"ILI",
            "traffic":"Traffic","etth1":"ETTh1","etth2":"ETTh2","ettm1":"ETTm1","ettm2":"ETTm2"}
    tables=[s.groupby(level=0)[["mse_previous_gain","mse_gain_vs_base","blend_mse_gain_vs_base"]].mean().sort_values("mse_gain_vs_base") for s in (paper,later)]
    allvals=np.concatenate([s.values.ravel() for s in tables])
    xmin,xmax=min(0,allvals.min()),max(0,allvals.max())
    margin=max(2,(xmax-xmin)*.12)
    for ax,tab,title in zip((a,b),tables,("论文标准测试段  ·  9 个数据集","后续时间段  ·  4 个 ETT 数据集")):
        y=np.arange(len(tab))
        ax.hlines(y,tab.iloc[:,0],tab.iloc[:,1],color="#AEC0C2",lw=2)
        ax.scatter(tab.iloc[:,0],y,label="上一版",marker="s",s=38,color="#758899",zorder=3)
        ax.scatter(tab.iloc[:,1],y,label="本轮锁定方案",s=55,color="#007C71",zorder=4)
        ax.scatter(tab.iloc[:,2],y+.12,label="等权融合（探索）",marker="D",s=36,color="#C57A3B",zorder=4)
        ax.axvline(0,color="#90A3A3",lw=.9)
        ax.set(yticks=y,yticklabels=[labels[n] for n in tab.index],xlabel="相对原版的 MSE 降幅（%）",
               xlim=(xmin-margin,xmax+margin),ylim=(-.65,len(y)-.35))
        ax.set_title(title,loc="left",fontsize=12,pad=15)
        ax.grid(axis="x",alpha=.18)
    f.text(.055,.93,"轻量预测改进在两个测试时期的表现",fontsize=22,weight="bold")
    f.text(.055,.867,"每个点代表一个数据集的四个预测跨度，各跨度等权；向右表示相对原版的误差更低。",fontsize=11)
    a.legend(loc="upper left",bbox_to_anchor=(-.18,-.19),frameon=False,ncol=3)
    f.savefig(RESULT/"两轮优化对比.png",dpi=300)
    plt.close(f)

if __name__=="__main__":
    paper=paired(RESULT/"test.csv")
    later=paired(RESULT/"later_ett.csv")
    assert len(paper)==36 and len(later)==16
    for name,df in (("标准测试",paper),("后续ETT",later)):
        period="standard" if name=="标准测试" else "later"
        blends=pd.read_csv(RESULT/"blend.csv").query("period==@period").set_index(["dataset","horizon"])
        assert blends.index.is_unique and len(blends)==len(df)
        for metric in ("mse","mae"):
            blend=df["blend_"+metric]=blends[metric]
            assert (blend <= (df["new_"+metric]+df["previous_"+metric])/2+3e-5).all()
            for ref in ("base","previous"):
                df["blend_"+metric+"_gain_vs_"+ref]=100*(1-blend/df[ref+"_"+metric])
        df.to_csv(RESULT/(name+"逐项结果.csv"),encoding="utf-8-sig")
        print(name,df.filter(like="gain").mean().round(3).to_dict())
        for col in ("mse_gain_vs_base","mse_gain_vs_previous"):
            g=df[col]
            print(col,"wins/ties/losses:",(g>1e-4).sum(),(abs(g)<=1e-4).sum(),(g< -1e-4).sum())
        print(df.groupby(level=0)[["mse_gain_vs_base","mse_gain_vs_previous"]].mean().round(2))
        print("worst vs previous:",df.mse_gain_vs_previous.idxmin(),df.mse_gain_vs_previous.min())
    plot(paper,later)
