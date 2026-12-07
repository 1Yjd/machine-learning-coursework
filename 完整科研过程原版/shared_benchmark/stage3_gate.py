"""Validation-only objective selection and immutable Stage 3 evaluation release."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

import stage3_runner as runner
from stage2_runner import file_sha, read_json, write_json

SHARED, ROOT, RUNS = runner.SHARED, runner.ROOT, runner.RUNS
DESIGN = SHARED/"stage3_design.json"
CHOICE = SHARED/"stage3_objective_choice.json"
RELEASE = SHARED/"stage3_release.json"


def path(label,seed,variant,key,phase="validation"):
    return runner.out_dir(label,seed,variant)/phase/(key+".json")


def record(label,seed,variant,key):
    return read_json(path(label,seed,variant,key))


def screen():
    if CHOICE.exists():
        return read_json(CHOICE)
    design=read_json(DESIGN)["r3"]
    cases=[key.replace(":","_") for key in design["screen_cases"]]
    normalized=[]
    provenance={}
    for weight in design["structured_candidates"]:
        m=weight["tag"]
        cells=[]
        for architecture in ("dlinear","r3"):
            label=f"{architecture}_{m}"
            for key in cases:
                val=path(label,2021,"full",key)
                row=read_json(val)
                denominator=record("v0_mse",2021,"full",key)
                assert row["windows"]==denominator["windows"]
                cells.append(row["MSE"]/denominator["MSE"])
                provenance[f"{label}/{key}"]=file_sha(val)
        normalized.append({**weight,"ratio":mean(cells),"matched_settings":len(cases)})
    selected=min(normalized,key=lambda r:(r["ratio"],r["freq"]+r["diff"]))
    output={"seed":2021,"selection_split":"validation","candidates":normalized,
            "selected":selected,"validation_sha256":provenance}
    write_json(CHOICE,output)
    return output


def split_args(bits):
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("phase")
    for name in ("method","label","variant","seed","gpu","freq","diff"):
        p.add_argument("--"+name,required=True)
    for name in ("datasets","horizons","cases"):
        p.add_argument("--"+name,nargs="+")
    args=p.parse_args(bits)
    args.seed=int(args.seed)
    args.freq=float(args.freq)
    args.diff=float(args.diff)
    return args


def training_commands():
    for plan in sorted((ROOT/".stage3_runtime").glob("*.json")):
        for _, cmd in read_json(plan):
            if len(cmd)>2 and Path(cmd[1]).name in ("stage3_runner.py","stage3_single_scale_runner.py") and cmd[2]=="train":
                args=split_args(cmd[2:])
                if args.variant=="single_scale" and Path(cmd[1]).name!="stage3_single_scale_runner.py":
                    continue
                yield args


def required(contract,selected):
    all36={f"{dataset}_{h}" for dataset,c in contract.items() for h in c["horizons"]}
    design=read_json(DESIGN)
    keys={}
    reps={f"{n}_{h}" for n in design["rep_datasets"] for h in contract[n]["horizons"]}
    for label in ("v0_mse","r1_v3","r2_v3","r3_mse",f"dlinear_{selected}",f"r3_{selected}"):
        keys[(label,2021,"full")]=all36
    for label in ("v0_mse","r1_v3","r2_v3",f"r3_{selected}"):
        for seed in (2022,2023):
            keys[(label,seed,"full")]=reps
    for name in ("r1","r2"):
        for variant in design[name]["variants"]:
            keys[(f"{name}_v3",2021,variant)]={case.replace(":","_") for case in design[name]["cases"]}
    r3=design["r3"]
    for method in ("dlinear","r3"):
        for suffix in ("freqonly","diffonly"):
            keys[(f"{method}_{suffix}",2021,"full")]={c.replace(":","_") for c in r3["single_objective_and_routing_cases"]}
    for variant in ("uniform","constant","shuffled_stats"):
        keys[(f"r3_{selected}",2021,variant)]={c.replace(":","_") for c in r3["single_objective_and_routing_cases"]}
    for label in ("r3_mse",f"dlinear_{selected}"):
        for seed in (2022,2023):
            keys[(label,seed,"full")]={c.replace(":","_") for c in r3["extra_matrix_seed_cases"]}
    return keys


def freeze(write=False):
    if not CHOICE.is_file():
        raise FileNotFoundError(CHOICE)
    choice=read_json(CHOICE)
    for address,digest in choice["validation_sha256"].items():
        label,key=address.split("/")
        assert file_sha(path(label,2021,"full",key))==digest
    selected=choice["selected"]["tag"]
    contract=read_json(SHARED/"data_contract.json")
    expected=required(contract,selected)
    jobs={}
    for cmd in training_commands():
        jobs.setdefault((cmd.label,cmd.seed,cmd.variant),[]).append(cmd)
    missing=[]
    records={}
    test_specs={}
    fallback={}
    for (label,seed,variant),keys in expected.items():
        specs=jobs.get((label,seed,variant),[])
        if not specs:
            missing.append(f"{label}/{seed}/{variant}: no job")
            continue
        first=specs[0]
        if any((a.method,a.freq,a.diff)!=(first.method,first.freq,first.diff) for a in specs):
            raise ValueError(f"Inconsistent frozen objective {label}")
        spec=dict(label=label,seed=seed,variant=variant,method=first.method,freq=first.freq,diff=first.diff)
        test_specs[(label,seed,variant)]={**spec,"cases":[]}
        test_specs[(label,seed,variant)]["cases"]=[k.rsplit("_",1)[0]+":"+k.rsplit("_",1)[1] for k in sorted(keys)]
        if variant=="single_scale":
            from stage3_single_scale_runner import identity
            code=identity(first)
        else:
            code=runner.identity(first)
        for key in sorted(keys):
            val=path(label,seed,variant,key)
            if not val.exists():
                missing.append(f"{label}/{seed}/{variant}/{key}")
                continue
            r=read_json(val)
            dataset,h=key.rsplit("_",1)
            horizons=int(h)
            c=contract[dataset]
            assert r["windows"]==c["val_end"]-c["train_end"]-horizons+1, val
            assert r["seed"]==seed and r["code_sha256"]==code, val
            assert r["gpu_free_at_start_mib"]>=8000 and r["physical_peak_mib"]<2048, val
            checkpoint=runner.out_dir(label,seed,variant)/"weights"/(key+".pt")
            assert r["checkpoint_sha256"]==file_sha(checkpoint), checkpoint
            records[f"{label}/{seed}/{variant}/{key}"]={"code":code,"validation":file_sha(val),
                                                        "checkpoint":r["checkpoint_sha256"]}
    if missing:
        print(json.dumps({"complete":len(records),"missing":len(missing),"examples":missing[:15]}))
        return False
    for arch,baseline in (("dlinear","v0_mse"),("r3","r3_mse")):
        joint=f"{arch}_{selected}"
        fallback[arch]={}
        for key in expected[(joint,2021,"full")]:
            a,b=record(baseline,2021,"full",key),record(joint,2021,"full",key)
            ok=b["MSE"] <= 1.005*a["MSE"] and (b["diff_mse"]<a["diff_mse"] or b["high_complex_l1"]<a["high_complex_l1"])
            fallback[arch][key]=joint if ok else baseline
    notes={}
    for route in ROOT.glob("0[123]_路线*"):
        log=route/"docs"/"03_完整实验分析与局限性讨论.md"
        if not log.is_file():
            raise FileNotFoundError(log)
        notes[route.name]=file_sha(log)
    payload={"utc":datetime.now(timezone.utc).isoformat(),"records":records,"test_specs":list(test_specs.values()),
             "validation_reports_sha256":notes,"stage3_objective_choice":choice,"adaptive_policy":fallback,
             "design_sha256":file_sha(DESIGN),
             "evaluation_protocol_sha256":file_sha(SHARED/"第三阶段执行协议.md")}
    if write:
        if RELEASE.exists():
            raise FileExistsError(RELEASE)
        stray_tests=sorted((SHARED/"stage3_runs").glob("*/seed*/*/test/*.json"))
        if stray_tests:
            raise RuntimeError(f"Found {len(stray_tests)} test records before Stage 3 release")
        assert len(notes)==3 and len(records)==510
        write_json(RELEASE,payload)
    print(json.dumps({"complete":len(records),"missing":0,"released":write,
                      "fallback_counts":{name:sum(label.endswith(selected) for label in rows.values())
                                         for name,rows in fallback.items()}}))
    return True


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=("screen","check","release"))
    cmd=args.parse_args().stage
    if cmd=="screen":
        print(json.dumps(screen()))
    else:
        raise SystemExit(0 if freeze(write=(cmd=="release")) else 3)
