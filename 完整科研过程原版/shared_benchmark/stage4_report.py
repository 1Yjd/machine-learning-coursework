"""Verify the frozen Stage 4 experiment and extend the presentation tables."""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import mean

from stage3_report import (
    ROOT, SHARED, ROUTES, PHASES, NAMES, js, sha, csv_write, dump,
    comparison, flatten, global_row, gain, split_key
)

RUNS=SHARED/"stage4_runs"
OLD=SHARED/"stage3_runs"
METHODS=("时域多尺度跨滞后与相位频谱凸混合",
         "冻结 DLinear 锚点、解析岭收缩跨通道残差",
         "中心化防饥饿异构专家与验证结构损失门控")
BASELINES=("r1_v3","r2_v3","r3_s11")
HEADER="\n## 锁定测试与结题结果\n\n".encode("utf-8")
DOC="04_v4终局融合突破与全链路总结.md"


def rows_for(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def snapshot(route, branch, name):
    current=route/branch/name
    archive=route/branch/"stage3_snapshot"/name
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        shutil.copyfile(current,archive)
        assert sha(archive)==sha(current)
    return archive


def stage3(label,seed,phase):
    return files(OLD/label/f"seed{seed}"/"full"/phase)


def stage4(label,seed,phase):
    return files(RUNS/label/f"seed{seed}"/phase)


def files(directory):
    return {p.stem:js(p) for p in directory.glob("*.json")}


def audit(release,design,contract):
    assert sha(SHARED/"stage4_design.json")==release["design_sha256"]
    for i,route in enumerate(ROUTES,1):
        evidence=(route/"docs"/DOC).read_bytes().split(HEADER,1)[0]
        assert hashlib.sha256(evidence).hexdigest()==release["reporting_validation_sha256"][str(i)]
    expected=release["records"]
    names={"/".join((p.parts[-4][1],p.parts[-3][4:],p.stem))
           for p in RUNS.glob("r?_v4/seed*/test/*.json")}
    assert names==set(expected), (set(expected)-names,names-set(expected))
    gpu={phase:dict(peak=0,free=math.inf,usage={2:0,3:0}) for phase in PHASES}
    for address,spec in expected.items():
        i,seed,key=address.split("/")
        ds,h=split_key(key)
        c=contract[ds]
        label=f"r{i}_v4"
        series=RUNS/label/f"seed{seed}"
        val=series/"validation"/(key+".json")
        test=series/"test"/(key+".json")
        assert sha(val)==spec["validation"]
        a,b=js(val),js(test)
        assert b["sealed_validation_sha256"]==spec["validation"]
        assert b["arm"]==spec["arm"]
        for arm,digest in spec["inputs"].items():
            assert sha(RUNS/arm/f"seed{seed}"/"validation"/(key+".json"))==digest
        for arm,digest in spec["candidate_weights"].items():
            if digest is not None:
                assert sha(RUNS/arm/f"seed{seed}"/"weights"/(key+".pt"))==digest
        for phase,r,first,last in (("validation",a,"train_end","val_end"),
                                   ("test",b,"val_end","test_end")):
            assert r["checkpoint_sha256"]==spec["checkpoint"] and r["code_sha256"]==spec["code"]
            assert r["source_checkpoint_sha256"]==spec["source"] and r["weights"]==spec["weights"]
            assert r["seed"]==int(seed) and r["windows"]==c[last]-c[first]-h+1 and r["lookback"]==c["lookback"]
            assert r["physical_peak_mib"]<2048 and r["gpu_free_at_start_mib"]>=8000 and r["gpu"] in (2,3)
            assert all(math.isfinite(r[m]) for m in ("MSE","MAE","inference_ms_per_microbatch"))
            g=gpu[phase]
            g["peak"]=max(g["peak"],r["physical_peak_mib"])
            g["free"]=min(g["free"],r["gpu_free_at_start_mib"])
            g["usage"][r["gpu"]]+=1
    for v in contract.values():
        assert sha(SHARED/"datasets"/v["file"])==v["sha256"].lower()
    assert len(expected)==252
    return gpu


def paired(ref,exp):
    return {m:comparison(ref,exp,m) for m in ("MSE","MAE")}


def format_row(values,i,r,seed,key):
    d,h=split_key(key)
    out=dict(dataset=d,horizon=h,seed=seed,label=f"r{i}_v4",variant="full",reference="matched_v0_mse")
    for phase in PHASES:
        a,b,c=values[phase]
        out.update(flatten(b[key],phase))
        for m in ("MSE","MAE"):
            out[phase+"_relative_"+m+"_gain_pct"]=gain(a[key],b[key],m)
            out[phase+"_relative_"+m+"_gain_vs_v3_pct"]=gain(c[key],b[key],m)
    out["selected_arm"]=r.get("arm",f"r{i}_v4")
    out["calibration_weights"]=json.dumps(r["weights"])
    return out


def calibration(rows,i,r,seed,key):
    d,h=split_key(key)
    full=r["summary"]["full"]["stats"]
    row=dict(dataset=d,horizon=h,seed=seed,selected_arm=r.get("arm",f"r{i}_v4"),
             validation_MSE=r["MSE"],validation_MAE=r["MAE"],params=r["params"],trainable=r["trainable_params"],
             calibration_seconds=r["calibration_seconds"])
    for name in ("early","late","gap","full"):
        block=r["summary"].get(name)
        row[f"{name}_windows"]=block["windows"] if block else 0
    if i==1:
        t,s=r["weights"]
        row.update(temporal_weight=t,spectral_weight=s,anchor_weight=1-t-s,
                   gate_status=r["gate"]["status"],anchor_mse=full["ee"],
                   temporal_mse=full["ee"]+2*full["et"]+full["tt"],
                   spectral_mse=full["ee"]+2*full["es"]+full["ss"])
    elif i==2:
        row.update(alpha=r["weights"],gate_status=r["gate"]["reason"],
                   direction_term=2*full["ed"],correction_energy=full["dd"],anchor_mse=full["ee"],
                   raw_v3_mse=full["ee"]+2*full["ed"]+full["dd"])
    else:
        mse=rows["r3_mse"][key]
        joint=rows["r3_s11"][key]
        row.update(mse_arm=mse["MSE"],joint_arm=joint["MSE"],
                   mse_arm_diff=mse["summary"]["full"]["stats"]["diff_mse"],
                   joint_arm_diff=joint["summary"]["full"]["stats"]["diff_mse"],
                   mse_arm_spectral=mse["summary"]["full"]["stats"]["complex_l1"],
                   joint_arm_spectral=joint["summary"]["full"]["stats"]["complex_l1"],
                   gate_status="structured" if r["arm"]=="r3_s11" else "mse")
    return row


def report():
    design=js(SHARED/"stage4_design.json")
    release=js(SHARED/"stage4_release.json")
    contract=js(SHARED/"data_contract.json")
    gpu=audit(release,design,contract)
    old_global=rows_for(SHARED/"stage3_global_comparison.csv")
    whole={"locked_count":len(release["records"]),"gpu":gpu,"routes":{}}
    global_rows=old_global[:2]
    reps=design["rep_datasets"]
    for i,route in enumerate(ROUTES,1):
        label=f"r{i}_v4"
        source=BASELINES[i-1]
        pp=snapshot(route,"results","version_progression_36settings.csv")
        mp=snapshot(route,"results","multiseed_results.csv")
        snapshot(route,"figures","03_version_progression.png")
        wide=rows_for(pp)
        assert len(wide)==36
        settings={f"{a['dataset']}_{a['horizon']}" for a in wide}
        rep={k for k in settings if split_key(k)[0] in reps}
        assert len(rep)==24
        valtest={phase:(stage3("v0_mse",2021,phase),stage4(label,2021,phase),stage3(source,2021,phase))
                 for phase in PHASES}
        archived={phase:files(SHARED/"stage2_v0"/"full"/phase) for phase in PHASES}
        assert all(set(group)==settings for tup in valtest.values() for group in tup)
        stats={"main":{},"multiseed":{},"calibration":{}}
        for phase in PHASES:
            a,b,c=valtest[phase]
            stats["main"][phase]={"matched":paired(a,b),"archived":paired(archived[phase],b),"prior":paired(c,b)}
        for row in wide:
            key=f"{row['dataset']}_{row['horizon']}"
            for phase in PHASES:
                a,b,c=valtest[phase]
                row.update(flatten(b[key],f"v4_{phase}"))
                for m in ("MSE","MAE"):
                    row[f"v4_{phase}_{m}_gain_pct"]=gain(archived[phase][key],b[key],m)
                    row[f"v4_{phase}_{m}_gain_vs_matched_v0_pct"]=gain(a[key],b[key],m)
                    row[f"matched_v0_{phase}_{m}"]=a[key][m]
            selected=valtest["validation"][1][key]
            row["v4_selected_arm"]=selected.get("arm",label)
            row["v4_gain_weights"]=json.dumps(selected["weights"])
        csv_write(route/"results"/"version_progression_36settings.csv",wide)
        extend=rows_for(mp)
        diagnostics=[]
        for seed in (2021,2022,2023):
            values={phase:(stage3("v0_mse",seed,phase),stage4(label,seed,phase),stage3(source,seed,phase))
                    for phase in PHASES}
            assert all(rep<=set(a) for row in values.values() for a in row)
            vv=values["validation"][1]
            for key in sorted(rep):
                extend.append(format_row(values,i,vv[key],seed,key))
            stats["multiseed"][str(seed)]={phase:paired({k:a[k] for k in rep},{k:b[k] for k in rep})
                    for phase,(a,b,c) in values.items()}
            raw_arms={arm:stage4(arm,seed,"validation") for arm in ("r3_mse","r3_s11")} if i==3 else {}
            for key,r in sorted(vv.items()):
                diagnostics.append(calibration(raw_arms,i,r,seed,key))
        csv_write(route/"results"/"multiseed_results.csv",extend)
        csv_write(route/"results"/"stage4_validation_gate_diagnostics.csv",diagnostics)
        full=[a for a in diagnostics if a["seed"]==2021]
        accepted={"1":"accepted","2":"accepted","3":"structured"}[str(i)]
        if i==1:
            active=lambda item:item["temporal_weight"]+item["spectral_weight"]>0
        elif i==2:
            active=lambda item:item["alpha"]>0
        else:
            active=lambda item:item["gate_status"]=="structured"
        stats["calibration"]={"main_active":sum(active(x) for x in full),
                              "all_active":sum(active(x) for x in diagnostics),
                              "main_purged_support":sum(bool(x["early_windows"] and x["late_windows"]) for x in full)}
        old_rows=[a for a in old_global if a["version"].startswith(f"路线{i} ")]
        assert len(old_rows)==3
        global_rows.extend(old_rows)
        b=valtest["test"][1]
        a=valtest["test"][0]
        item=global_row(f"路线{i} v4",METHODS[i-1],"种子2021锁定测试",
                        [r["params"] for r in b.values()],[r["trainable_params"] for r in b.values()],
                        archived["test"],b)
        for m in ("MSE","MAE"):
            item[f"matched_v0_{m}_relative_gain_pct"]=comparison(a,b,m)["mean_gain_pct"]
        global_rows.append(item)
        whole["routes"][str(i)]=stats
    csv_write(SHARED/"stage4_global_comparison.csv",global_rows)
    whole["global"]=global_rows
    dump(SHARED/"stage4_final_summary.json",whole)
    print(json.dumps({"complete":whole["locked_count"],"gpu":gpu,"routes":{
        i:{phase:r["main"][phase]["matched"]["MSE"]["mean_gain_pct"] for phase in PHASES}
        for i,r in whole["routes"].items()}},ensure_ascii=False))


if __name__=="__main__":
    report()
