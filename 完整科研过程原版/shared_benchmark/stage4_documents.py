"""Write the Stage 4 validation chapter before release and append verified locked results."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

from stage4_report import ROOT, SHARED, ROUTES, DOC, HEADER, js, rows_for

VHEADER="\n## 完整验证与冻结策略\n\n"
ROOT_HEADER="\n## 第四阶段全链路科研总表\n\n"
EXPLANATION={
 1:"文献调研提出频谱建模与非平稳外推的互补性。v1 用低秩复谱映射换取参数效率。v2 验证了近端支路的重要性，也暴露了无条件桥接会伤害稳定周期。v3 放开带宽并加入相位复现门，多尺度分解和高次谐波在预设反例中得到了实证，整表仍受圆周频率结构限制。v4 把完整跨滞后表达力放回可训练的时域支路，在有时间稳定证据时才注入冻结的全带宽 v3 预测。",
 2:"跨通道文献给出共享变量表示的效率动机。v1 学得低秩同相交互，也产生了负迁移。v2 的安全门收窄其尾部代价，门前修正仍可能放大。v3 隔离底座、去局部均值并构造滞后视图，决定性的 Traffic/96 例子显示方向项有利但修正能量抵消了收益。v4 沿用方向网络，用可追溯的闭式系数缩小步长。",
 3:"专家混合与结构化训练的文献指向工况适应和多步误差依赖。v1 的中心化同构专家取得了收益。v2 的异构锚点保护随机游走，却会使其他专家饿死。v3 的辅助梯度缓解坍缩，未中心化的主专家在水平漂移时付出代价，结构损失也未稳定改善形态。v4 对主专家和路由统计实施中心化，保留辅助梯度，并只在安全门通过时部署联合损失检查点。"
}
PREEXISTING={
 1:"## 结果与局限",
 2:"## 第四阶段实测结果",
 3:"## 按时间顺序的验证结果"
}


def before_tests():
    info=js(SHARED/"stage4_validation_only.json")
    for i,route in enumerate(ROUTES,1):
        p=route/"docs"/DOC
        body=p.read_text(encoding="utf-8").split(VHEADER,1)[0]
        suffix=""
        if i==3 and "\n## 选择、反例与局限\n" in body:
            suffix="\n## 选择、反例与局限\n"+body.split("\n## 选择、反例与局限\n",1)[1].rstrip()
        body=body.split(PREEXISTING[i],1)[0].rstrip()+suffix
        body=body.replace("待填入共享协议确定的时间边界、各格拟合权重、回退原因和逐格配对指标。","")
        body=body.replace("本文件只记录训练和按时间顺序划分的验证证据", "本文件的封存正文记录训练和按时间顺序划分的验证证据")
        body=body.replace("；","。").replace("# 路线二 v4：","# 路线二 v4 · ").replace("# 第四阶段：","# 第四阶段 · ")
        r=info[str(i)]["summary"]
        assert sum(r["size"].values())==84
        examples=r["fixed_cases"]
        lines=[EXPLANATION[i],"",
               "[文献与问题诊断](01_文献调研与问题诊断.md) · [前两阶段迭代日志](02_Idea推演与版本迭代日志_v0_to_v3.md) · [第三阶段验证归因](03_完整实验分析与局限性讨论.md)","",
               f"主种子完整验证覆盖 36 格。v4 绝对 MSE / MAE 为 {r['mse']:.6f} / {r['mae']:.6f}。相对同种子 v0 的逐格平均降幅为 {r['mse_gain']:+.2f}% / {r['mae_gain']:+.2f}%。相对上一版 v3，逐格平均 MSE 降幅为 {r['versus_v3_pct']:+.2f}%。",
               ""]
        target,action={1:("时频修正","至少一个时频分量权重为正"),
                       2:("跨通道修正","收缩系数为正"),
                       3:("结构化目标","联合损失臂通过验证安全门")}[i]
        lines.extend([f"主设置有 {r['main_active']}/36 格启用{target}。启用条件为{action}。两侧均有不相交目标支持的主设置为 {r['main_purged_support']}/36。下表逐项比较使用标准化尺度与相同验证原点。",
                      "","| 预指定设置 | 同种子 v0 MSE | v3 MSE | v4 MSE | 冻结策略 |",
                      "|---|---:|---:|---:|---|"])
        for key,a in examples.items():
            if i==1:
                t,s=a["weights"]
                policy=f"时域 {t:.4f}，频谱 {s:.4f}"
                if t==0 and s==0:
                    policy="精确回退 DLinear"
            elif i==2:
                policy=f"α = {a['weights']:.5f}" if a["weights"] else "精确回退 DLinear"
            else:
                policy="联合损失" if a["candidate"]=="r3_s11" else "纯 MSE 回退"
            lines.append(f"| {key} | {a['baseline']:.6f} | {a['v3']:.6f} | {a['mse']:.6f} | {policy} |")
        lines+=["","| 同一 24 格代表性面板 | 验证平均 MSE 降幅 | 验证平均 MAE 降幅 |",
                "|---|---:|---:|"]
        for seed,a in sorted(r["same_seed_panel"].items()):
            assert a["coverage"]==24
            lines.append(f"| {seed} | {a['mse_gain']:+.2f}% | {a['mae_gain']:+.2f}% |")
        lines+=[""]
        if i==1:
            values=list(info["1"]["cases"]["2021"].values())
            t=sum(x["weights"][0]>0 for x in values)
            s=sum(x["weights"][1]>0 for x in values)
            both=sum(all(x["weights"]) for x in values)
            lines.append(f"主设置中时域有正权重 {t} 格，频谱有正权重 {s} 格，两支同时有权重 {both} 格。冻结频谱预测保留 v3 本身的趋势与周期外推，因此混合的作用不能全部归因于 FFT 子模块。")
            selected=examples["exchange_rate_720"]
            m0,m3,m4=selected["baseline"],selected["v3"],selected["mse"]
            lines+=["",f"Exchange-Rate/720 仅有 41 个合法验证起点，无法构建两块。安全回退使 v4 的 MSE 为 {m4:.6f}，和干净 DLinear 的 {m0:.6f} 相同，而该格 v3 为 {m3:.6f}。这是一处保守规则已知放弃 v3 优势的代价。"]
        elif i==2:
            a=examples["traffic_96"]
            f=a["summary"]["full"]["stats"]
            optimum=-f["ed"]/max(f["dd"],1e-18)
            lines.append(f"Traffic/96 全验证集重新分解得方向项 {2*f['ed']:+.6f}、修正能量 {f['dd']:.6f}，全段不受约束反事实步长为 {optimum:.5f}。冻结增益为 {a['weights']:.5f}，对前半段拟合和后半段复核负责。全段反事实系数只用于机理核验。")
            z=a["reason"]
            front=a["summary"]["early"]["stats"]
            tail=a["summary"]["late"]["stats"]
            eg=100*z["blocks"]["early"]["candidate_relative_gain"]
            lg=100*z["blocks"]["late"]["candidate_relative_gain"]
            lines+=["",f"前块拟合得到 α={z['candidate']:.5f}，在前块的相对 MSE 降幅为 {eg:+.3f}%，后块为 {lg:+.3f}%。后块修正能量 {tail['dd']:.6f}，前块为 {front['dd']:.6f}。方向项为负只支持存在一个足够小的有益步长，无法保证前块的有效步长适用于后块。"]
            weak=info["2"]["cases"]["2022"]["etth2_192"]
            w=weak["reason"]["blocks"]
            lines+=["",f"种子 2022 的 ETTh2/192 同时通过两块验证，候选增益在前后块分别带来 {100*w['early']['candidate_relative_gain']:+.3f}% 和 {100*w['late']['candidate_relative_gain']:+.3f}%。跨中点的 {weak['summary']['gap']['windows']} 窗仍使完整验证 MSE 变化为 {100*w['full']['applied_relative_gain']:+.3f}% 降幅。两个目标不交叠的时间块可用于认证，完整验证仍需单独统计。"]
        else:
            values=list(info["3"]["cases"]["2021"].values())
            raw=mean(100*(1-v["joint_arm"]["MSE"]/v["mse_arm"]["MSE"]) for v in values)
            chosen=mean(100*(1-v["mse"]/v["mse_arm"]["MSE"]) for v in values)
            lines.append(f"全部配置都使用联合损失时，相对同架构 MSE 臂的验证逐格 MSE 降幅为 {raw:+.2f}%。应用安全门后为 {chosen:+.2f}%。该差值包含验证选择，不能当作独立泛化证据。主专家使用中心化的线性组合，预测随输入平移而同比平移，门控保持不变。")
        cases=js(route/"results/stage4_validation_examples.json")
        lines+=["","### 预指定窗口","",
                "以下 MSE 在固定起点的全部通道与步长上计算。曲线只展示预指定的一个通道。"]
        for c in cases:
            x=c["all_channel_mse"]
            lines.append(f"- {c['dataset']}/{c['horizon']}，原点 {c['origin']}，v0、v3、v4 的局部 MSE 分别为 {x['v0']:.6f}、{x['v3']:.6f}、{x['v4']:.6f}。")
            if i==3:
                m=c["mechanism"]
                a0,p0,l0=m["v4_gate_mass"]
                lines.append(f"  对各通道施加固定平移后，v3 和 v4 的最大预测等变偏差分别为 {m['v3_equivariance_max_abs']:.6g} 和 {m['v4_equivariance_max_abs']:.6g}。v4 三个专家的平均门值依次为 {a0:.4f}、{p0:.4f}、{l0:.4f}。")
        lines+=["","[窗口原始数值](../results/stage4_validation_examples.json) · [验证记录和拟合证据](../../shared_benchmark/stage4_validation_only.json) · [执行协议](../../shared_benchmark/第四阶段执行协议.md)",""]
        p.write_bytes((body+VHEADER+"\n".join(lines)).encode("utf-8"))
        print(i,hashlib.sha256(p.read_bytes()).hexdigest())


def after_tests():
    data=js(SHARED/"stage4_final_summary.json")
    release=js(SHARED/"stage4_release.json")
    for i,route in enumerate(ROUTES,1):
        p=route/"docs"/DOC
        prefix=p.read_bytes().split(HEADER,1)[0]
        assert hashlib.sha256(prefix).hexdigest()==release["reporting_validation_sha256"][str(i)]
        rows=rows_for(route/"results/version_progression_36settings.csv")
        r=data["routes"][str(i)]
        lines=["绝对误差按 36 格等权平均。降幅先与归档 v0 逐格配对再等权平均。v4 对干净同种子 v0 的对比另列。",
               "","| 版本 | 验证 MSE / MAE | 测试 MSE / MAE | 测试 MSE / MAE 降幅 |",
               "|---|---:|---:|---:|"]
        for ver in ("v0","v1","v2","v3","v4"):
            summary=[mean(float(row[f"{ver}_{phase}_{m}"]) for row in rows)
                     for phase in ("validation","test") for m in ("MSE","MAE")]
            gains=[mean(float(row[f"{ver}_test_{m}_gain_pct"]) for row in rows) for m in ("MSE","MAE")]
            lines.append(f"| {ver} | {summary[0]:.6f} / {summary[1]:.6f} | {summary[2]:.6f} / {summary[3]:.6f} | {gains[0]:+.2f}% / {gains[1]:+.2f}% |")
        a=r["main"]["test"]["matched"]
        b=r["main"]["test"]["prior"]
        mm=a["MSE"]; ma=a["MAE"]
        tail=(f"最明显的受损格是 {mm['worst'][0]}（{mm['worst'][1]:+.2f}%）。" if mm["worse"] else
              "以 0.00001 个百分点为持平阈值，未观察到受损格。")
        lines+=["",f"v4 对干净同种子 v0 的锁定测试 MSE / MAE 平均降幅为 {mm['mean_gain_pct']:+.2f}% / {ma['mean_gain_pct']:+.2f}%。MSE 胜、平、负分别为 {mm['better']}、{mm['tie']}、{mm['worse']}。相对上一版 v3，测试 MSE 平均降幅为 {b['MSE']['mean_gain_pct']:+.2f}%。最明显的优势格是 {mm['best'][0]}（{mm['best'][1]:+.2f}%）。{tail}",
                "","| 种子 | 共同 24 格验证 MSE / MAE 降幅 | 共同 24 格测试 MSE / MAE 降幅 |",
                "|---:|---:|---:|"]
        for seed,ss in sorted(r["multiseed"].items()):
            a,b=ss["validation"],ss["test"]
            lines.append(f"| {seed} | {a['MSE']['mean_gain_pct']:+.2f}% / {a['MAE']['mean_gain_pct']:+.2f}% | {b['MSE']['mean_gain_pct']:+.2f}% / {b['MAE']['mean_gain_pct']:+.2f}% |")
        n=sum(s["test"]["MSE"]["mean_gain_pct"]>0 for s in r["multiseed"].values())
        lines+=["",f"代表面板中 {n}/3 个种子的 MSE 平均下降。重叠预测窗共享观测，而且不同种子共享测试日期。该结果刻画初始化稳定性，不能当作三个独立测试数据集。",
                ""]
        if i==1:
            lines.append("与 v3 的变化同时包含增强时域模型及验证混合。时域分支还带一个低秩跨通道补偿，因此整表性能变化无法单独归因于相位复现门或通道独立时域表达。数据体制变化会影响验证系数的迁移。")
        elif i==2:
            lines.append("门控为零时输出精确等于模型内部的冻结锚点。门控打开时，闭式步长的最优性只对拟合块的目标成立。锁定测试包含了该迁移误差，因而不会把验证内的步长代数保证外推到部署。")
        else:
            lines.append("路线三只测试预先选定的损失臂。分别重训的两个候选臂仅在验证端有完整配对，因此锁定测试评价的是安全门策略。")
        lines+=["","[五代逐项对照](../results/version_progression_36settings.csv) · [同种子面板](../results/multiseed_results.csv) · [门控校准明细](../results/stage4_validation_gate_diagnostics.csv)",
                "",
                "[五代演进图](../figures/03_version_progression.png) · [验证门控图](../figures/04_validation_gate.png) · [预指定预测窗](../figures/04_validation_examples.png) · [阶段三原对照](../results/stage3_snapshot/version_progression_36settings.csv)",""]
        p.write_bytes(prefix+HEADER+"\n".join(lines).encode("utf-8"))
        nav=route/"README.md"
        title="\n## 第四阶段 v4 结题\n\n"
        orig=nav.read_text(encoding="utf-8").split(title,1)[0]
        nav.write_bytes((orig+title+
            f"[终局融合与全链路报告](docs/{DOC}) · [五代逐项 CSV](results/version_progression_36settings.csv) · "
            "[多种子 CSV](results/multiseed_results.csv) · [五代演进图](figures/03_version_progression.png)\n\n"
            "第三阶段原结果表和演进图仍保留其原字节副本。独立复跑应在保留共享数据及旧模型检查点的隔离项目副本执行，并避免载入当前阶段的封存清单。"
            "\n\n[第三阶段表归档](results/stage3_snapshot/) · [第四阶段运行入口](../shared_benchmark/stage4_runner.py)\n").encode("utf-8"))

    root=ROOT/"README.md"
    old=root.read_text(encoding="utf-8").split(ROOT_HEADER,1)[0]
    gpu=data["gpu"]
    peak=max(x["peak"] for x in gpu.values())
    free=min(x["free"] for x in gpu.values())
    text=[f"阶段四共封存并执行 {data['locked_count']} 项配对测试。GPU 2 与 GPU 3 的开跑前最小空闲显存为 {free} MiB，记录进程峰值为 {peak} MiB。v4 的匹配基线是同种子干净 DLinear。为便于纵向横表比较，下表统一显示相对归档 v0 的降幅。",
          "",
          "| 版本 | 核心机制 | 总参数 / 可训参数 | 测试 MSE（降幅） | 测试 MAE（降幅） | MSE 胜/平/负 |",
          "|---|---|---:|---:|---:|---:|"]
    for a in data["global"]:
        text.append(f"| {a['version']} | {a['mechanism']} | {a['params']} / {a['trainable_params']} | {float(a['test_MSE']):.6f} ({float(a['MSE_relative_gain_pct']):+.2f}%) | {float(a['test_MAE']):.6f} ({float(a['MAE_relative_gain_pct']):+.2f}%) | {a['wins']}/{a['ties']}/{a['losses']} |")
    mg=max(data["global"],key=lambda x:float(x["MSE_relative_gain_pct"]))
    ag=max(data["global"],key=lambda x:float(x["MAE_relative_gain_pct"]))
    abs_m=min(data["global"],key=lambda x:float(x["test_MSE"]))
    abs_a=min(data["global"],key=lambda x:float(x["test_MAE"]))
    text+=["",f"逐格平均相对降幅按 MSE 排名第一的是 {mg['version']}（{float(mg['MSE_relative_gain_pct']):+.2f}%），按 MAE 排名第一的是 {ag['version']}（{float(ag['MAE_relative_gain_pct']):+.2f}%）。绝对误差等权均值最低的分别是 {abs_m['version']} 的 MSE {float(abs_m['test_MSE']):.6f} 和 {abs_a['version']} 的 MAE {float(abs_a['test_MAE']):.6f}。两种汇总对基准误差较大的格赋予不同权重。",
           "", "[全局对照 CSV](shared_benchmark/stage4_global_comparison.csv) · [全局图](shared_benchmark/stage4_global_comparison.png) · [封存清单](shared_benchmark/stage4_release.json) · [评测协议](shared_benchmark/第四阶段执行协议.md)",""]
    for route in ROUTES:
        text.append(f"- [{route.name}](<{route.name}/docs/{DOC}>)")
    root.write_bytes((old+ROOT_HEADER+"\n".join(text)+"\n").encode("utf-8"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("validation","locked"))
    a=p.parse_args()
    before_tests() if a.phase=="validation" else after_tests()
