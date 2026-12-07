"""Summarize paired Stage 3 route-two validation runs before the central release."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent/"shared_benchmark"
RESULTS = ROUTE/"results"
RUNS = SHARED/"stage3_runs"
R2 = RUNS/"r2_v3"
V0 = SHARED/"stage2_v0/full"
V1 = RESULTS/"stage2/v1_lowrank/full"
V2 = RESULTS/"stage2/v2_protected/full"
DESIGN = json.loads((SHARED/"stage3_design.json").read_text(encoding="utf-8-sig"))
CONTRACT = json.loads((SHARED/"data_contract.json").read_text(encoding="utf-8-sig"))
ALL = [(ds,h) for ds,item in CONTRACT.items() for h in item["horizons"]]
OUTPUT = ROUTE/"docs/03_完整实验分析与局限性讨论.md"
BEGIN = "<!-- generated stage3 paired evidence start -->"
END = "<!-- generated stage3 paired evidence end -->"


def record(folder, split, ds, h):
    return json.loads((folder/split/f"{ds}_{h}.json").read_text(encoding="utf-8-sig"))


def gain(new, ref):
    return 100*(1-new/ref)


def check_pair(a,b):
    assert a["seed"]==b["seed"] and a["windows"]==b["windows"] and a["channels"]==b["channels"]


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]+
                    ["| "+" | ".join(map(str,r))+" |" for r in rows])


def frame(split):
    rows, seed_rows, controls = [], [], []
    for ds,h in ALL:
        baseline, old1, old2 = [record(d,split,ds,h) for d in (V0,V1,V2)]
        v3 = record(R2/"seed2021/full",split,ds,h)
        for r in (baseline,old1,old2):
            check_pair(r,v3)
        assert v3["anchor_sha256"]==baseline["checkpoint_sha256"]
        out = dict(dataset=ds,H=h,windows=v3["windows"],channels=v3["channels"])
        for name, model in (("v0",baseline),("v1",old1),("v2",old2),("v3",v3)):
            for metric in ("MSE","MAE"):
                out[f"{name}_{metric}"]=model[metric]
                out[f"{name}_{metric}_gain_v0_pct"]=gain(model[metric],baseline[metric])
        for metric in ("MSE","MAE"):
            out["v3_"+metric+"_gain_v2_pct"]=gain(v3[metric],old2[metric])
        if split=="validation":
            target_base = np.array(baseline["channel_mse"])
            target = np.array(v3["channel_mse"])
            # Zero-baseline targets have no finite relative gain. Their absolute increases
            # still count toward the fraction of harmed target channels.
            valid = target_base>0
            out["harmed_channels_pct"]=100*(target>target_base).mean()
            out["p10_channel_gain_pct"]=np.quantile(gain(target[valid],target_base[valid]),.10) if np.any(valid) else np.nan
            out.update(v3["model_diagnostics"])
            out.update({k:v3[k] for k in ("params","trainable_params","physical_peak_mib","train_seconds","inference_ms_per_microbatch","microbatch","batch","best_epoch")})
        rows.append(out)
        if ds in DESIGN["rep_datasets"]:
            for seed in DESIGN["seeds"]:
                actual = record(R2/f"seed{seed}/full",split,ds,h)
                refdir = V0 if seed==2021 else RUNS/"v0_mse"/f"seed{seed}/full"
                ref = record(refdir,split,ds,h)
                check_pair(actual,ref)
                assert actual["anchor_sha256"]==ref["checkpoint_sha256"]
                s = dict(dataset=ds,H=h,seed=seed,windows=actual["windows"])
                for metric in ("MSE","MAE"):
                    s[f"v3_{metric}"] = actual[metric]
                    s[f"own_anchor_{metric}"] = ref[metric]
                    s[f"{metric}_gain_pct"] = gain(actual[metric],ref[metric])
                seed_rows.append(s)
        if f"{ds}:{h}" in DESIGN["r2"]["cases"]:
            for variant in DESIGN["r2"]["variants"]:
                alt = record(R2/"seed2021"/variant,split,ds,h)
                check_pair(alt,v3)
                assert alt["anchor_sha256"]==baseline["checkpoint_sha256"]
                controls.append(dict(dataset=ds,H=h,variant=variant,full_MSE=v3["MSE"],full_MAE=v3["MAE"],
                                     control_MSE=alt["MSE"],control_MAE=alt["MAE"],
                                     full_MSE_gain_pct=gain(v3["MSE"],alt["MSE"]),full_MAE_gain_pct=gain(v3["MAE"],alt["MAE"]),
                                     full_trainable=v3["trainable_params"],control_trainable=alt["trainable_params"]))
    a,b,c = map(pd.DataFrame,(rows,seed_rows,controls))
    assert (len(a),len(b),len(c))==(36,72,15)
    lag = pd.read_csv(RESULTS/"stage3_training_lag_groups.csv")[["dataset","H","lag_positive"]]
    c=c.merge(lag,on=["dataset","H"],validate="many_to_one")
    metrics = ["v3_MSE","v3_MAE","MSE_gain_pct","MAE_gain_pct"]
    gs=b.groupby(["dataset","H"])[metrics].agg(["mean","std"]).reset_index()
    gs.columns = ["_".join(y for y in x if y) if isinstance(x,tuple) else x for x in gs.columns]
    for name,data in (("paired",a),("seed_values",b),("seed_mean_sd",gs),("ablations",c)):
        data.to_csv(RESULTS/f"stage3_{split}_{name}.csv",index=False)
    return a,b,c,gs


def summarize(split,tables):
    a,b,c,gs=tables
    kind = "验证" if split=="validation" else "锁定测试"
    parts = [f"## 主种子{kind}与多种子复核",
             "每个任务先对所有合法原点、全部目标和提前步逐元素计算 MSE、MAE。相对降幅为 100 × (1 − 本模型误差 / 同格参照误差)，跨任务等权平均。改善/持平/退化计数沿用共享汇总的容差，降幅绝对值 ≤ 0.00001 个百分点时计为持平。各数据集有四个预测长度。"]
    rows=[]
    for name in ("v0","v1","v2","v3"):
        gm,ga=a[f"{name}_MSE_gain_v0_pct"],a[f"{name}_MAE_gain_v0_pct"]
        rows.append([name,f"{a[name+'_MSE'].mean():.6f}",f"{a[name+'_MAE'].mean():.6f}",f"{gm.mean():+.3f}%",f"{ga.mean():+.3f}%",
                    f"{(gm>1e-5).sum()}/{(gm.abs()<=1e-5).sum()}/{(gm< -1e-5).sum()}"])
    parts.append(table(["版本","36 格平均 MSE","36 格平均 MAE","MSE 降幅","MAE 降幅","MSE 改善/持平/退化"],rows))
    best=a.loc[a.v3_MSE_gain_v0_pct.idxmax()]; worst=a.loc[a.v3_MSE_gain_v0_pct.idxmin()]
    parts.append(f"v3 相对 v2 的 MSE 平均降幅为 {a.v3_MSE_gain_v2_pct.mean():+.3f}%，MAE 为 {a.v3_MAE_gain_v2_pct.mean():+.3f}%。以原版锚点为参照，36 格 MSE 降幅中位数为 {a.v3_MSE_gain_v0_pct.median():+.3f}%，最大为 {best.dataset}/{int(best.H)}（{best.v3_MSE_gain_v0_pct:+.3f}%），最小为 {worst.dataset}/{int(worst.H)}（{worst.v3_MSE_gain_v0_pct:+.3f}%）。")
    dataset_rows=[]
    for ds,subset in a.groupby("dataset",sort=False):
        dataset_rows.append([ds,f"{subset.v3_MSE.mean():.5f}",f"{subset.v3_MAE.mean():.5f}",
                            f"{subset.v3_MSE_gain_v0_pct.mean():+.3f}%",f"{subset.v3_MAE_gain_v0_pct.mean():+.3f}%"])
    parts.extend([table(["数据集","v3 平均 MSE","v3 平均 MAE","v3 对锚点 MSE 降幅","v3 对锚点 MAE 降幅"],dataset_rows),
                  f"[36 项逐格绝对误差、规模与配对降幅](../results/stage3_{split}_paired.csv)"])
    if split=="validation":
        parts.append(f"以 v0 逐通道 MSE 为参照，逐任务受损通道比例的等权均值为 {a.harmed_channels_pct.mean():.2f}%，通道降幅第 10 百分位数的任务均值为 {a.p10_channel_gain_pct.mean():+.2f}%。36 格门值均值为 {a.gate_mean.mean():.3f}，归一化实际修正绝对值均值为 {a.relative_correction_mean.mean():.3f}。后者以锚点导出的尺度 s 为分母，逐原点诊断再作平均。")
        shifts=a[[f"attention_view_{i}" for i in (1,2,3,5,6,7)]].sum(axis=1)
        parts.append(f"每个目标和提前步桶对 8 个视图分配注意力。逐任务先平均目标、步桶及原点，6 个非零偏移视图合计权重的任务中位数为 {shifts.median():.3f}，范围 {shifts.min():.3f}–{shifts.max():.3f}；均匀基准为 0.750。每格平均熵取指数后的有效视图数中位数为 {np.exp(a.view_entropy).median():.2f}/8。权重并非领先关系的直接测量；同一时段的多种视图可含冗余信号。")
        failure=pd.read_csv(RESULTS/"stage3_validation_traffic_failure.csv")
        row=failure[failure.segment=="all"].iloc[0]
        fail_diag=a[(a.dataset=="traffic") & (a.H==96)].iloc[0]
        parts.extend(["### 当前版本的失效机制",
                      f"另按已完成的 36 格验证表选取 MSE 退化最多的 Traffic/96。这个例子是事后诊断，与前述事前固定的 Exchange/336 窗口分开解释。全 {int(row.windows)} 个原点中，相对 v0 的通道 MSE 上升者为 {int(row.harmed_channels)}/{int(row.channels)}，退化分散在整个通道集合。设底座误差 e=a−y、修正 d=ŷ−a，逐元素恒等式 ΔMSE=mean(2ed)+mean(d²) 将 MSE 增量 {row.change_mse:.6f} 分为方向项 {row.signed_alignment_term:+.6f} 和修正能量 {row.correction_energy:.6f}。逐元素中，修正与理想方向 y−a 相反的比例为 {100*row.wrong_direction_fraction:.1f}%。",
                      f"方向项为负，说明这批修正与目标所需方向整体存在正向对应。其平方能量大于该方向收益的绝对值，所以即使限幅仍出现过度修正。仅作数学诊断，对冻结预测统一乘上事后系数 α，平方误差曲线的最低点 −mean(2ed)/(2 mean(d²)) 为 {(-row.signed_alignment_term/(2*row.correction_energy)):.3f}，远小于模型实际使用的 1。所有正式验证及测试仍按被冻结的原始模型评分。",
                      f"此任务门均值为 {fail_diag.gate_mean:.3f}，平均视图熵仅 {fail_diag.view_entropy:.4f} nats（均匀时为 ln 8 ≈ 2.079）。每个目标／步桶的权重几乎集中在一个视图，但不同目标可以选不同视图。集中度和误差上升同时出现，尚不能据此判断由哪一个偏移导致退化。[全体及近中远步桶的误差恒等式](../results/stage3_validation_traffic_failure.csv) · [仅用验证行的复算](../scripts/stage3_current_failure.py)"])
        parts.append(f"36 个 v3 主种子任务的记录训练时长合计 {a.train_seconds.sum()/3600:.3f} 进程小时，单任务中位数 {a.train_seconds.median():.1f} 秒。该计时包括模型初始化、加载锚点、图捕获及训练，复用原归档锚点的历史训练成本不计入。每进程 NVML 峰值最大为 {a.physical_peak_mib.max():.0f} MiB。取高通道任务的实际微批量可控制峰值，跨任务的单次微批延迟随微批量而变。")
        scaling_path=RESULTS/"gpu_scaling.csv"
        if scaling_path.is_file():
            sc=pd.read_csv(scaling_path)
            sc_rows=[]
            for (channels,batch), group in sc.groupby(["channels","batch"]):
                v0=group[group.version=="v0"].iloc[0]
                v3=group[group.version=="v3"].iloc[0]
                sc_rows.append([int(channels),int(batch),f"{v0.latency_p50_ms:.3f}",f"{v3.latency_p50_ms:.3f}",
                                f"{v3.latency_p95_ms:.3f}",f"{v3.allocated_peak_mib:.2f}",int(v3.physical_process_mib)])
            parts.extend(["固定 L=336、H=720，以 ETTh1、Weather、Electricity、Traffic 的真实验证窗和检查点测量。各配置先热身 8 次，再用 36 对 CUDA event 量完整前向。设备进程占用包含 CUDA 上下文与缓存。",
                          table(["通道数","B","v0 P50 (ms)","v3 P50 (ms)","v3 P95 (ms)","v3 分配器峰值 (MiB)","v3 进程占用 (MiB)"],sc_rows),
                          "[逐配置 GPU 记录和检查点哈希](../results/gpu_scaling.csv) · [显存与延迟图](../figures/03_gpu_scaling.png)"])
    parts.append(f"### {kind}消融")
    pivot=c.pivot(index=["dataset","H"],columns="variant",values="full_MSE_gain_pct").reset_index()
    parts.append(table(["任务","full 对零偏移 MSE 降幅","full 对自身视图 MSE 降幅","full 对无保护 MSE 降幅"],
                       [[f"{r.dataset}/{r.H}",f"{r.zero_shift:+.3f}%",f"{r.self_only:+.3f}%",f"{r.unprotected:+.3f}%"] for r in pivot.itertuples()]))
    shift=c[c.variant=="zero_shift"]
    yes=shift[shift.lag_positive].full_MSE_gain_pct
    no=shift[~shift.lag_positive].full_MSE_gain_pct
    parts.append(f"训练内时滞正组 {len(yes)} 格的 full 相对零偏移平均 MSE 降幅为 {yes.mean():+.3f}%，非正组 {len(no)} 格的中位降幅为 {no.median():+.3f}%。预设门槛为正组至少改善 0.5%、其余任务的中位恶化不超过 0.5%；本分割{'满足' if yes.mean()>=.5 and no.median()>=-.5 else '未同时满足'}两个数值条件。非正组只有 Exchange/336，无法检验该组在其他数据集上能否复现。五个格的 full 相对 self_only 平均降幅 {pivot.self_only.mean():+.3f}%，相对 unprotected 平均降幅 {pivot.unprotected.mean():+.3f}%。[逐格 MSE、MAE、参数及分组](../results/stage3_{split}_ablations.csv)")
    parts.append(f"### 代表性 24 格的{kind}种子差异")
    means=b.groupby("seed")[["MSE_gain_pct","MAE_gain_pct"]].mean()
    count=(b.groupby(["dataset","H"]).MSE_gain_pct.min()>0).sum()
    parts.append(table(["种子","相对同种子底座平均 MSE 降幅","相对同种子底座平均 MAE 降幅"],
                       [[seed,f"{r.MSE_gain_pct:+.3f}%",f"{r.MAE_gain_pct:+.3f}%"] for seed,r in means.iterrows()]))
    parts.append(f"六个数据集 × 四个预测长度均有三粒种子。{count}/24 格在三粒种子上均有正 MSE 降幅。逐格三粒种子相对 MSE 降幅的样本标准差中位数为 {gs.MSE_gain_pct_std.median():.3f} 个百分点，最大为 {gs.MSE_gain_pct_std.max():.3f} 个百分点。该离散度描述重复训练，不是对重叠预测原点的独立样本置信区间。[72 项逐种子绝对误差及各自锚点](../results/stage3_{split}_seed_values.csv) · [24 格均值与样本标准差](../results/stage3_{split}_seed_mean_sd.csv)")
    return "\n\n".join(parts)


if __name__=="__main__":
    if (SHARED/"stage3_release.json").exists():
        raise RuntimeError("The pre-release validation report is frozen.")
    sections=[summarize("validation",frame("validation"))]
    original=OUTPUT.read_text(encoding="utf-8")
    if BEGIN in original:
        left,tail=original.split(BEGIN,1)
        _,right=tail.split(END,1)
    else:
        left,right=original,""
    OUTPUT.write_text(left.rstrip()+"\n\n"+BEGIN+"\n"+"\n\n".join(sections)+"\n"+END+"\n"+right.lstrip("\n"),encoding="utf-8")
