"""Inspect validation cases fixed using Stage 2 evidence and Stage 2 weak groups."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared_benchmark"
sys.path.insert(0, str(SHARED))
from validation_v0 import read_series, checkpoint_for, load_model_class

ARCHIVE = next(ROOT.parent.glob("00_*/DLinear-ETTh1"))
V2 = ROOT / "results/stage2/v2_protected/full"
V3 = SHARED / "stage3_runs/r2_v3/seed2021/full"
FIXED = [("exchange_rate", 336), ("exchange_rate", 720), ("etth2", 96), ("ili", 60)]


def version(name, length, horizon, c):
    directory = ROOT / "versions" / name / "model.py"
    spec = importlib.util.spec_from_file_location(name, directory)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model(length, horizon, c)


def record(folder, stem):
    return json.loads((folder/"validation"/(stem+".json")).read_text())


def load(model, weights, digest):
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == digest
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def write(dest, rows):
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def add_case_report(cases, groups):
    target=next(r for r in cases if (r["dataset"],r["H"])==("exchange_rate",336))
    a,b,c=[target[k+"_window_mse"] for k in ("v0","v2","v3")]
    paragraphs=["## 锁定验证原点的预测轨迹与同伴干预",
                f"在 Exchange/336 的预选窗上，v0、v2、v3 的 MSE 分别为 {a:.5f}、{b:.5f}、{c:.5f}。v3 相对 v2 的降幅为 {100*(1-c/b):+.2f}%，相对冻结底座为 {100*(1-c/a):+.2f}%。下图上半部使用同一纵轴呈现标准化观测和三种预测，下半部把实际修正与该原点可用的正负限幅并列。图中控制目标通道自身历史，用结束于原点前 2H 步的其他通道历史替换当期同伴。",
                "![预先选定的汇率失效窗口及同伴干预](../figures/03_validation_failure_case.png)",
                "[预测曲线、每步门与尺度](../results/stage3_validation_exchange_failure_curve.csv) · [合成正负对照及 CPU 扩展性图](../figures/03_mechanism_checks.png)",
                "相同干预在四个任务的全体合法验证原点上逐一执行，各任务只统计事先选定的目标通道。变化 RMS 衡量固定模型对同伴替换的敏感性。替换也改变了同伴的历史分布，MSE 的变化同时包括这种分布移动的影响。"]
    lines=["| 任务 / 目标 | 原点数 | 当前同伴 MSE | 过时同伴 MSE | 预测变化 RMS |",
           "|---|---:|---:|---:|---:|"]
    for r in cases:
        lines.append(f"| {r['dataset']}/{r['H']} · {r['channel_name']} | {r['windows']} | {r['v3_channel_mse']:.5f} | {r['v3_stale_peers_channel_mse']:.5f} | {r['peer_intervention_change_rms']:.5f} |")
    paragraphs.append("\n".join(lines))
    paragraphs.extend(["[四项验证案例的配对结果](../results/stage3_validation_cases_scored.csv)",
                       "弱组按第二阶段早于正式验证的训练尾段代理分数定义。每个目标与提前步桶各有一个标签。先在每格内累计全部原点和未来点的平方误差，再汇总标签相同的格。下表恶化比例的分母为各组的目标×步桶数。"])
    lines=["| 任务 | 组 | 目标×桶 | v0 MSE | v2 MSE | v3 MSE | v2→v3 对锚点的恶化格占比 |","|---|---|---:|---:|---:|---:|---:|"]
    for r in groups:
        lines.append(f"| {r['dataset']}/{r['H']} | {r['group']} | {r['cells']} | {r['v0_mse']:.5f} | {r['v2_mse']:.5f} | {r['v3_mse']:.5f} | {r['v2_harmed_vs_v0_pct']:.1f}% → {r['v3_harmed_vs_v0_pct']:.1f}% |")
    paragraphs.append("\n".join(lines))
    paragraphs.append("[逐组数据](../results/stage3_validation_weak_groups.csv) · [逐原点复算脚本](../scripts/stage3_channel_cases.py)")
    weak={r["dataset"]+"_"+str(r["H"]):r for r in groups if r["group"]=="weak"}
    ex,ili=weak["exchange_rate_336"],weak["ili_60"]
    paragraphs.append(f"固定底座减轻了 Exchange/336 的旧版失效，弱组的受损格比例由 {ex['v2_harmed_vs_v0_pct']:.1f}% 降至 {ex['v3_harmed_vs_v0_pct']:.1f}%。同样的保护也放弃了一些原有收益：ILI/60 的弱组 MSE 由 v2 的 {ili['v2_mse']:.5f} 回到 {ili['v3_mse']:.5f}，高于 v0 的 {ili['v0_mse']:.5f}。模型能保证预测值接近底座；弱组的误差能改善多少仍依任务而异。")
    block_lines=[]
    for ds,h in FIXED:
        filename=f"stage3_validation_blocks_{ds}_{h}.csv"
        with (ROOT/"results"/filename).open(encoding="utf-8") as f:
            blocks=list(csv.DictReader(f))
        vals=[float(row["v3_anchor_gain_pct"]) for row in blocks]
        span=(f"{min(vals):+.2f}% 至 {max(vals):+.2f}%" if len(vals)>1 else f"{vals[0]:+.2f}%")
        block_lines.append(f"{ds}/{h} 有 {len(vals)} 块，块内 MSE 降幅为 {span} [逐块结果](../results/{filename})")
    paragraphs.extend(["验证窗口共享未来标签。再按原始目标时间切出宽 2H 的互不重叠块，尾块长度至少为 H 时保留。每块只统计所有 H 步真值都落在本块的原点。"+ "。".join(block_lines)+"。块数只有一时，无法从该分割估计跨块波动。多块的范围是描述性统计；这些块仍可能有长期相关。"])
    doc=ROOT/"docs/03_完整实验分析与局限性讨论.md"
    begin,end="<!-- measured case start -->","<!-- measured case end -->"
    original=doc.read_text(encoding="utf-8")
    if begin in original:
        left,tail=original.split(begin,1)
        _,right=tail.split(end,1)
    else:
        left,right=original,""
    doc.write_text(left.rstrip()+"\n\n"+begin+"\n"+"\n\n".join(paragraphs)+"\n"+end+"\n"+right.lstrip("\n"),encoding="utf-8")


@torch.inference_mode()
def analyze(ds, h, legacy_only):
    stem = f"{ds}_{h}"
    xx, dates, train, end, names = read_series(SHARED, ds)
    c = len(names)
    length = 104 if ds=="ili" else 336
    tensor = torch.from_numpy(xx)
    refs = [record(SHARED/"stage2_v0/full", stem), record(V2,stem)]
    original = load_model_class(ARCHIVE)(SimpleNamespace(seq_len=length,pred_len=h,enc_in=c,individual=False))
    models = [load(original,checkpoint_for(ARCHIVE,ds,h),refs[0]["checkpoint_sha256"]),
              load(version("v2_protected",length,h,c),V2/"weights"/(stem+".pt"),refs[1]["checkpoint_sha256"])]
    if not legacy_only:
        refs.append(record(V3,stem))
        models.append(load(version("v3_lag_stabilized",length,h,c),V3/"weights"/(stem+".pt"),refs[2]["checkpoint_sha256"]))
        assert refs[2]["anchor_sha256"] == refs[0]["checkpoint_sha256"]
    origins = torch.arange(train,end-h+1)
    windows = []
    intervals = models[1].intervals
    counts = len(origins)*torch.tensor([b-a for a,b in intervals]).expand(c,3)
    sse = torch.zeros(len(models),c,3,dtype=torch.float64)
    for t in origins.split(24):
        x, y = tensor[t[:,None]+torch.arange(-length,0)],tensor[t[:,None]+torch.arange(h)]
        losses = []
        for i, model in enumerate(models):
            sq = (model(x)-y).square()
            losses.append(sq.mean(1))
            for k,(a,b) in enumerate(intervals):
                sse[i,:,k] += sq[:,a:b].sum((0,1),dtype=torch.float64)
        windows.append(torch.stack(losses,1))
    for i, r in enumerate(refs):
        obtained = sse[i].sum()/counts.sum()
        assert np.isclose(float(obtained),r["MSE"],rtol=3e-5,atol=3e-6), (ds,h,i,float(obtained),r["MSE"])
    # Choose one failure using v2 and v0 alone. Fix the channel with highest excess
    # SSE across all validation origins, then the origin nearest the 90th percentile
    # of that channel's increased window MSE. Percentile choice avoids a single maximum.
    window_mse = torch.cat(windows)
    excess = window_mse[:,1]-window_mse[:,0]
    ch = int(excess.mean(0).argmax())
    row = int((excess[:,ch]-excess[:,ch].quantile(.9)).abs().argmin())
    origin = int(origins[row])
    loc = ROOT / "results"
    selected = dict(dataset=ds,H=h,windows=len(origins),channel=ch,channel_name=str(names[ch]),
                    original_origin=origin,first_target_date=str(dates[origin]),
                    v0_window_mse=float(window_mse[row,0,ch]),v2_window_mse=float(window_mse[row,1,ch]))
    if legacy_only:
        return selected, []
    selected["v3_window_mse"] = float(window_mse[row,2,ch])
    # All origins within a target-time block must keep the entire H-step label
    # inside that block. Blocks have disjoint labels, though training histories
    # or longer-range serial dependence can still connect them.
    blocks = []
    for start in range(train, end, 2*h):
        stop = min(start+2*h,end)
        if stop-start<h:
            continue
        first,last = start-train,stop-h-train
        estimates = window_mse[first:last+1].mean((0,2))
        blocks.append(dict(dataset=ds,H=h,first_raw_target=start,end_raw_target_exclusive=stop,
                           target_time_span=stop-start,n_origins=last-first+1,
                           v0_mse=float(estimates[0]),v2_mse=float(estimates[1]),v3_mse=float(estimates[2]),
                           v3_anchor_gain_pct=float(100*(1-estimates[2]/estimates[0]))))
    write(loc/f"stage3_validation_blocks_{stem}.csv",blocks)
    stale = torch.zeros(2,dtype=torch.float64)
    for t in origins.split(24):
        current = tensor[t[:,None]+torch.arange(-length,0)]
        delayed = tensor[t[:,None]-2*h+torch.arange(-length,0)].clone()
        delayed[:,:,ch] = current[:,:,ch]
        y = tensor[t[:,None]+torch.arange(h),ch]
        natural = models[2](current)[:,:,ch]
        replacement = models[2](delayed)[:,:,ch]
        stale[0] += (replacement-y).square().sum(dtype=torch.float64)
        stale[1] += (replacement-natural).square().sum(dtype=torch.float64)
    selected.update(v3_channel_mse=window_mse[:,2,ch].mean().item(),
                    v3_stale_peers_channel_mse=float(stale[0]/(len(origins)*h)),
                    peer_intervention_change_rms=float((stale[1]/(len(origins)*h)).sqrt()))
    if (ds,h) == ("exchange_rate",336):
        x = tensor[None,origin-length:origin]
        base, delta, scale, gate, attn = models[2].components(x)
        predictions = [m(x)[0,:,ch].tolist() for m in models]
        delayed = tensor[None,origin-length-2*h:origin-2*h].clone()
        delayed[:,:,ch] = x[:,:,ch]
        stale_prediction = models[2](delayed)[0,:,ch].tolist()
        points = []
        for k in range(-min(72,length),h):
            d = dict(relative_step=k+1,raw_time=origin+k,date=str(dates[origin+k]),actual=float(xx[origin+k,ch]))
            if k<0:
                d.update(v0=None,v2=None,v3=None,v3_stale_peers=None,correction=None,scale=None,gate=None)
            else:
                bucket = next(j for j,(a,b) in enumerate(intervals) if a<=k<b)
                d.update(v0=predictions[0][k],v2=predictions[1][k],v3=predictions[2][k],v3_stale_peers=stale_prediction[k],
                         correction=float(delta[0,ch,k]),scale=float(scale[0,ch,0]),gate=float(gate[0,ch,bucket]))
            points.append(d)
        write(loc/"stage3_validation_exchange_failure_curve.csv",points)
    rows = []
    mask = models[1].weak_mask
    for label, m in (("weak",mask),("other",~mask)):
        mse = sse[:,m].sum(1)/counts[m].sum()
        rows.append(dict(dataset=ds,H=h,group=label,windows=len(origins),cells=int(m.sum()),
                         v0_mse=float(mse[0]),v2_mse=float(mse[1]),v3_mse=float(mse[2]),
                         v2_harmed_vs_v0_pct=float((sse[1,m]>sse[0,m]).double().mean()*100),
                         v3_harmed_vs_v0_pct=float((sse[2,m]>sse[0,m]).double().mean()*100)))
    return selected, rows


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    selections, groups = [], []
    for ds,h in FIXED:
        sel, rows = analyze(ds,h,args.legacy_only)
        selections.append(sel)
        groups.extend(rows)
    name = "stage3_validation_cases_preregistered.csv" if args.legacy_only else "stage3_validation_cases_scored.csv"
    write(ROOT/"results"/name, selections)
    if groups:
        write(ROOT/"results/stage3_validation_weak_groups.csv",groups)
        add_case_report(selections,groups)
