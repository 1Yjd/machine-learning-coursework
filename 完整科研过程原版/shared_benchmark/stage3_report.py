"""Build matched Stage 3 artifacts from the sealed validation and test records."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parent.parent
SHARED=ROOT/"shared_benchmark"
RUNS=SHARED/"stage3_runs"
ROUTES=sorted(ROOT.glob("0[123]_路线*"))
VERS=(("v1_spectral","v2_bridge"),("v1_lowrank","v2_protected"),("v1_router","v2_heterogeneous"))
PHASES=("validation","test")
FIELDS=("MSE","MAE","params","trainable_params","best_epoch","train_seconds","train_peak_mib",
        "eval_peak_mib","physical_peak_mib","inference_ms_per_microbatch","batch","microbatch","windows")
NAMES={"etth1":"ETTh1","etth2":"ETTh2","ettm1":"ETTm1","ettm2":"ETTm2","electricity":"Electricity",
       "traffic":"Traffic","weather":"Weather","exchange_rate":"Exchange-Rate","ili":"ILI"}


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def csv_write(path,rows):
    if not rows:
        raise ValueError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def split_key(key):
    name,h=key.rsplit("_",1)
    return name,int(h)


def gain(base,now,metric):
    return 100*(1-now[metric]/base[metric])


def comparison(a,b,metric):
    assert set(a)==set(b)
    vals={key:gain(a[key],b[key],metric) for key in b}
    tie=1e-5
    return dict(mean_gain_pct=mean(vals.values()),median_gain_pct=median(vals.values()),
                better=sum(v>tie for v in vals.values()),tie=sum(abs(v)<=tie for v in vals.values()),
                worse=sum(v<-tie for v in vals.values()),best=max(vals.items(),key=lambda i:i[1]),
                worst=min(vals.items(),key=lambda i:i[1]),mean_error=mean(x[metric] for x in b.values()))


def path_records(folder):
    return {p.stem:js(p) for p in folder.glob("*.json")}


def stage2(route,phase):
    prior=route/"results"/"stage2"
    names=VERS[ROUTES.index(route)]
    return {
        "v0":path_records(SHARED/"stage2_v0"/"full"/phase),
        "v1":path_records(prior/names[0]/"full"/phase),
        "v2":path_records(prior/names[1]/"full"/phase)}


def stage3(label,seed=2021,variant="full",phase="validation"):
    return path_records(RUNS/label/f"seed{seed}"/variant/phase)


def flatten(row,prefix):
    return {prefix+"_"+k:row.get(k) for k in FIELDS}


def pair_row(key,label,variant,seed,reference,phase_records,base_ref):
    dataset,horizon=split_key(key)
    row=dict(dataset=dataset,horizon=horizon,seed=seed,label=label,variant=variant,reference=reference)
    for phase in PHASES:
        data=phase_records[phase][key]
        row.update(flatten(data,phase))
        for metric in ("MSE","MAE"):
            row[phase+"_relative_"+metric+"_gain_pct"]=gain(base_ref[phase][key],data,metric)
        for k in ("first_mse","diff_mse","high_complex_l1","diff_power_ratio"):
            if k in data:
                row[phase+"_"+k]=data[k]
        if phase=="validation":
            row.update({"diagnostic_"+n:v for n,v in data.get("model_diagnostics",{}).items()})
    return row


def audit(release,contract):
    expected=release["records"]
    actual_tests={"/".join((p.parts[-5],p.parts[-4][4:],p.parts[-3],p.stem))
                  for p in RUNS.glob("*/seed*/*/test/*.json")}
    assert actual_tests==set(expected), (set(expected)-actual_tests,actual_tests-set(expected))
    accounting={p:{"maximum_process_mib":0,"minimum_preflight_free_mib":math.inf,"gpu":{2:0,3:0}} for p in PHASES}
    for address, frozen in expected.items():
        label,seed,variant,case=address.split("/")
        dirname=RUNS/label/f"seed{seed}"/variant
        dataset,h=split_key(case)
        c=contract[dataset]
        train=dirname/"validation"/(case+".json")
        test=dirname/"test"/(case+".json")
        weight=dirname/"weights"/(case+".pt")
        assert sha(weight)==frozen["checkpoint"] and sha(train)==frozen["validation"], address
        a,b=js(train),js(test)
        assert a["checkpoint_sha256"]==b["checkpoint_sha256"]==frozen["checkpoint"]
        assert a["code_sha256"]==b["code_sha256"]==frozen["code"]
        for phase,r,key in (("validation",a,"val_end"),("test",b,"test_end")):
            first=c["train_end"] if key=="val_end" else c["val_end"]
            assert r["windows"]==c[key]-first-h+1
            assert int(seed)==r["seed"] and r["horizon"]==h and r["lookback"]==c["lookback"]
            assert r["physical_peak_mib"]<2048 and r["gpu"] in (2,3)
            assert r["gpu_free_at_start_mib"]>=8000
            log=accounting[phase]
            log["maximum_process_mib"]=max(log["maximum_process_mib"],r["physical_peak_mib"])
            log["minimum_preflight_free_mib"]=min(log["minimum_preflight_free_mib"],r["gpu_free_at_start_mib"])
            log["gpu"][r["gpu"]]+=1
            assert all(math.isfinite(r[n]) for n in ("MSE","MAE","inference_ms_per_microbatch"))
    for c in contract.values():
        assert sha(SHARED/"datasets"/c["file"])==c["sha256"].lower()
    return len(expected),accounting


def stage3_common(label,seed=2021,variant="full"):
    return {phase:stage3(label,seed,variant,phase) for phase in PHASES}


def nested_pair(contract,key,ref,now):
    return {phase:{m:gain(ref[phase][key],now[phase][key],m) for m in ("MSE","MAE")} for phase in PHASES}


def orthogonal(tag,release):
    labels=("v0_mse",f"dlinear_{tag}","r3_mse",f"r3_{tag}")
    labels_values={label:stage3_common(label) for label in labels}
    keys=labels_values["v0_mse"]["validation"]
    rows=[]
    adaptive=[]
    aggregate={}
    for phase in PHASES:
        for key in sorted(keys):
            dataset,h=split_key(key)
            z,g,a,ag=[labels_values[label][phase][key] for label in labels]
            row={"dataset":dataset,"horizon":h,"phase":phase}
            for m in ("MSE","MAE"):
                d=z[m]
                row.update({m+"_v0_mse":z[m],m+"_v0_structured":g[m],m+"_abal_mse":a[m],m+"_abal_structured":ag[m],
                            m+"_architecture_gain_pct":100*(z[m]-a[m])/d,
                            m+"_loss_gain_dlinear_pct":100*(z[m]-g[m])/d,
                            m+"_loss_gain_abal_pct":100*(a[m]-ag[m])/d,
                            m+"_interaction_gain_pct":100*(a[m]+g[m]-ag[m]-z[m])/d})
            rows.append(row)
            for name,base in (("dlinear","v0_mse"),("r3","r3_mse")):
                selected=release["adaptive_policy"][name][key]
                r=labels_values[selected][phase][key]
                reference=labels_values[base][phase][key]
                adaptive.append(dict(dataset=dataset,horizon=h,phase=phase,architecture=name,chosen=selected,
                                     MSE=r["MSE"],MAE=r["MAE"],MSE_gain_pct=gain(reference,r,"MSE"),
                                     MAE_gain_pct=gain(reference,r,"MAE")))
    for phase in PHASES:
        rs=[r for r in rows if r["phase"]==phase]
        aggregate[phase]={field:mean(r[field] for r in rs) for field in rs[0] if "_gain_" in field and field.endswith("_pct")}
        for name in ("dlinear","r3"):
            cohort=[r for r in adaptive if r["phase"]==phase and r["architecture"]==name]
            aggregate[phase][name+"_adaptive_MSE_gain_pct"]=mean(r["MSE_gain_pct"] for r in cohort)
            aggregate[phase][name+"_val_policy_structured_count"]=sum(r["chosen"].endswith(tag) for r in cohort)
    return rows,adaptive,aggregate


def historical_calibration(base):
    parent,=ROOT.glob("00_前期*")
    path=parent/"DLinear-ETTh1"/"structured_forecast"/"标准测试逐项结果.csv"
    with path.open(encoding="utf-8-sig",newline="") as f:
        records={f"{r['dataset']}_{r['horizon']}":r for r in csv.DictReader(f)}
    assert len(records)==36
    metrics=next(iter(records.values()))
    for name in ("new_mse","new_mae"):
        assert name in metrics,path
    vals={key:{"MSE":float(r["new_mse"]),"MAE":float(r["new_mae"])} for key,r in records.items()}
    locked_base={key:{"MSE":float(r["base_mse"]),"MAE":float(r["base_mae"])} for key,r in records.items()}
    return {m:comparison(locked_base,vals,m) for m in ("MSE","MAE")}


def global_row(name,mechanism,coverage,params,trainable,base,new):
    metrics={m:comparison(base,new,m) for m in ("MSE","MAE")}
    def rng(seq):
        if not seq:
            return "case-specific"
        return str(min(seq)) if min(seq)==max(seq) else f"{min(seq)}–{max(seq)}"
    by_dataset={n:mean(gain(base[k],new[k],"MSE") for k in new if split_key(k)[0]==n)
                for n in sorted({split_key(case)[0] for case in new})}
    best=max(by_dataset,key=by_dataset.get)
    worst=min(by_dataset,key=by_dataset.get)
    return dict(version=name,mechanism=mechanism,n=len(new),
                best_dataset=NAMES[best],best_dataset_MSE_gain_pct=by_dataset[best],
                worst_dataset=NAMES[worst],worst_dataset_MSE_gain_pct=by_dataset[worst],
                params=rng(params),trainable_params=rng(trainable),scope=coverage,
                test_MSE=metrics["MSE"]["mean_error"],test_MAE=metrics["MAE"]["mean_error"],
                MSE_relative_gain_pct=metrics["MSE"]["mean_gain_pct"],MAE_relative_gain_pct=metrics["MAE"]["mean_gain_pct"],
                wins=metrics["MSE"]["better"],ties=metrics["MSE"]["tie"],losses=metrics["MSE"]["worse"])


def main():
    release=js(SHARED/"stage3_release.json")
    contract=js(SHARED/"data_contract.json")
    assert sha(SHARED/"stage3_design.json")==release["design_sha256"]
    assert sha(SHARED/"第三阶段执行协议.md")==release["evaluation_protocol_sha256"]
    for route in ROUTES:
        p=route/"docs"/"03_完整实验分析与局限性讨论.md"
        original=p.read_bytes().split("\n## 第三阶段锁定测试与结题对照\n\n".encode(),1)[0]
        assert hashlib.sha256(original).hexdigest()==release["validation_reports_sha256"][route.name],p
    n,accounting=audit(release,contract)
    tag=release["stage3_objective_choice"]["selected"]["tag"]
    labels=("r1_v3","r2_v3",f"r3_{tag}")
    result={"locked_assessments":n,"gpu_accounting":accounting,"choice":release["stage3_objective_choice"],
            "route":{},"orthogonal":{},"baseline":{}}
    global_rows=[]
    descriptions=[
        ("低秩复数频谱","桥接与端点双路门控","全带宽逐频复增益、相位复现性与尺度趋势"),
        ("原始水平低秩通信","训练尾部可靠性门","冻结 DLinear、去均值滞后视图与限幅"),
        ("同构动态专家","异构专家与保守水平锚","防饥饿异构专家与训练期结构损失")
    ]
    for i,route in enumerate(ROUTES,1):
        directory=route/"results"
        label=labels[i-1]
        main3=stage3_common(label)
        phase_values={phase:{**stage2(route,phase),"v3":main3[phase]} for phase in PHASES}
        original={phase:phase_values[phase]["v0"] for phase in PHASES}
        cases=set(original["validation"])
        assert len(cases)==36 and all(set(rows)==cases for vers in phase_values.values() for rows in vers.values())
        route_stats=result["route"][str(i)]={"label":label,"name":route.name,"paired":{},"multiseed":{}}
        for phase in PHASES:
            data=phase_values[phase]
            route_stats["paired"][phase]={key:{m:comparison(data["v0"],data[key],m) for m in ("MSE","MAE")}
                                          for key in ("v1","v2","v3")}
            route_stats["paired"][phase]["v3_vs_v2"]={m:comparison(data["v2"],data["v3"],m) for m in ("MSE","MAE")}
        wide=[]
        for key in sorted(cases):
            dataset,h=split_key(key)
            row={"dataset":dataset,"horizon":h,"seed":2021,"lookback":contract[dataset]["lookback"]}
            for phase in PHASES:
                for v,records in phase_values[phase].items():
                    row.update(flatten(records[key],f"{v}_{phase}"))
                    for m in ("MSE","MAE"):
                        row[f"{v}_{phase}_{m}_gain_pct"]=gain(original[phase][key],records[key],m)
            wide.append(row)
        csv_write(directory/"version_progression_36settings.csv",wide)
        ablation=[]
        for spec in release["test_specs"]:
            experiment,seed,variant=spec["label"],spec["seed"],spec["variant"]
            if seed!=2021:
                continue
            if i in (1,2) and (experiment!=label or variant=="full"):
                continue
            if i==3 and experiment not in {"v0_mse","r3_mse",f"dlinear_{tag}",label,
                   "r3_freqonly","r3_diffonly","dlinear_freqonly","dlinear_diffonly"}:
                continue
            arm=stage3_common(experiment,seed,variant)
            reference=main3 if (i in (1,2) or variant!="full") else stage3_common("v0_mse")
            if i==3 and experiment.endswith(("freqonly","diffonly")) and spec["method"]=="r3":
                reference=stage3_common("r3_mse")
            for key in sorted(arm["validation"]):
                row=pair_row(key,experiment,variant,seed,"full" if i in (1,2) or variant!="full"
                             else ("r3_mse" if experiment in ("r3_freqonly","r3_diffonly") else "v0_mse"),arm,reference)
                ablation.append(row)
        csv_write(directory/"ablation_results.csv",ablation)
        multi=[]
        for seed in (2021,2022,2023):
            matched=stage3_common("v0_mse",seed) if (i!=2 or seed!=2021) else original
            candidate=stage3_common(label,seed)
            keys={k for k in candidate["validation"] if split_key(k)[0] in js(SHARED/"stage3_design.json")["rep_datasets"]}
            assert len(keys)==24
            for key in sorted(keys):
                multi.append(pair_row(key,label,"full",seed,"archived_v0" if i==2 and seed==2021 else "matched_v0_mse",
                                      candidate,matched))
            route_stats["multiseed"][str(seed)]={phase:{m:comparison({k:matched[phase][k] for k in keys},
                         {k:candidate[phase][k] for k in keys},m) for m in ("MSE","MAE")} for phase in PHASES}
            if i==3:
                for alt in ("r3_mse",f"dlinear_{tag}","v0_mse"):
                    candidates=stage3_common(alt,seed)
                    for key in sorted(k for k in candidates["validation"] if k in keys):
                        multi.append(pair_row(key,alt,"full",seed,"matched_v0_mse",candidates,matched))
        csv_write(directory/"multiseed_results.csv",multi)
        dump(directory/"stage3_paired_summary.json",route_stats)
        if i==1:
            b=original["test"]
            v0=[r["params"] for r in b.values()]
            global_rows.append(global_row("v0 DLinear","通道独立趋势/余项线性映射","归档模型同环境重评",v0,v0,b,b))
            a=historical_calibration(b)
            global_rows.append(dict(version="00 预锁定滚动校正",mechanism="冻结主干、部署残差反馈与岭回归",
               n=36,params="依设置变化",trainable_params="依设置变化",scope="历史标准测试，阶段二锁定校正",
               test_MSE=a["MSE"]["mean_error"],test_MAE=a["MAE"]["mean_error"],
               MSE_relative_gain_pct=a["MSE"]["mean_gain_pct"],MAE_relative_gain_pct=a["MAE"]["mean_gain_pct"],
               wins=a["MSE"]["better"],ties=a["MSE"]["tie"],losses=a["MSE"]["worse"]))
            result["baseline"]["archived_calibration"]=a
            result["baseline"]["clean_v0_vs_archived"]={phase:{m:comparison(original[phase],
                stage3("v0_mse",phase=phase),m) for m in ("MSE","MAE")} for phase in PHASES}
        for j,(v,what) in enumerate(zip(("v1","v2","v3"),descriptions[i-1]),1):
            rows=phase_values["test"][v]
            global_rows.append(global_row(f"路线{i} v{j}",what,"种子2021锁定测试",
                [r["params"] for r in rows.values()],[r.get("trainable_params",r["params"]) for r in rows.values()],
                original["test"],rows))
    matrix,adaptive,agg=orthogonal(tag,release)
    csv_write(ROUTES[2]/"results"/"orthogonal_matrix.csv",matrix)
    csv_write(ROUTES[2]/"results"/"validation_selected_fallback.csv",adaptive)
    result["orthogonal"]=agg
    result["global"]=global_rows
    csv_write(SHARED/"stage3_global_comparison.csv",global_rows)
    dump(SHARED/"stage3_final_summary.json",result)
    print(json.dumps({"locked_assessments":n,"route":{k:{ph:{v:round(inner[v]["MSE"]["mean_gain_pct"],4)
        for v in ("v1","v2","v3")} for ph,inner in d["paired"].items()} for k,d in result["route"].items()},
        "orthogonal":agg},ensure_ascii=False))


if __name__=="__main__":
    main()
