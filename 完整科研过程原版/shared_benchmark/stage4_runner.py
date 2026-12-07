"""Run Stage 4 with sealed component models and chronological validation calibration."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import stage2_runner as base
import stage3_runner as prior
from probe_cuda import check_binding, require_capacity, verify_process_memory
from stage3_graph_training import train_graph
from stage3_metrics import full_metrics
from stage4_calibration import observe, r1_fit, r3_choose

ROOT, SHARED, ARCHIVE = base.ROOT, base.SHARED, base.ARCHIVE
RUNS = SHARED / "stage4_runs"
DESIGN = SHARED / "stage4_design.json"
RELEASE = SHARED / "stage4_release.json"
DESIGNS = {1:"v4_hybrid_timefreq",2:"v4_shrunk_lag_coupling",3:"v4_centered_regime_experts"}
TRAIN_ARMS = {1:("r1_v4",),2:("r2_v4",),3:("r3_mse","r3_s11")}
STD_ARMS = {i:f"r{i}_v4" for i in DESIGNS}


def route_dir(i):
    route, = ROOT.glob(f"0{i}_路线*")
    return route


def version(i):
    return route_dir(i)/"versions"/DESIGNS[i]


def arm_dir(label, seed):
    return RUNS/label/f"seed{seed}"


def metric_path(label, seed, split, key):
    return arm_dir(label,seed)/split/(key+".json")


def weight_path(label,seed,key):
    return arm_dir(label,seed)/"weights"/(key+".pt")


def identity(i):
    sha=hashlib.sha256()
    paths=[SHARED/n for n in ("stage4_runner.py","stage4_calibration.py","stage4_design.json",
                "stage3_runner.py","stage3_graph_training.py","stage3_metrics.py","stage2_runner.py","probe_cuda.py",
                "data_contract.json")]
    paths.append(ARCHIVE/"LTSF-Linear/models/DLinear.py")
    dirs=[version(i)]
    if i in (1,2):
        dirs.append(prior.version_dir("r"+str(i)))
    for directory in dirs:
        paths.extend(p for p in sorted(directory.glob("*")) if p.is_file() and p.suffix in (".py",".json"))
    for p in paths:
        sha.update(p.relative_to(ROOT).as_posix().encode())
        sha.update(p.read_bytes())
    return sha.hexdigest()


def required(contract,seed):
    names=contract if seed==2021 else base.read_json(DESIGN)["rep_datasets"]
    return {f"{d}_{h}" for d in names for h in contract[d]["horizons"]}


def prior_weight(label,seed,key):
    p=prior.out_dir(label,seed,"full")/"weights"/(key+".pt")
    v=prior.out_dir(label,seed,"full")/"validation"/(key+".json")
    rec=base.read_json(SHARED/"stage3_release.json")["records"][f"{label}/{seed}/full/{key}"]
    assert base.file_sha(p)==rec["checkpoint"] and base.file_sha(v)==rec["validation"],p
    return p,rec["checkpoint"]


def stage4_sources(i, seed, key, d, h):
    if i==1:
        v0,v0_sha=prior_weight("v0_mse",seed,key)
        spec,spec_sha=prior_weight("r1_v3",seed,key)
        return {"baseline":v0,"spectral":spec}, {"baseline":v0_sha,"spectral":spec_sha}
    if i==2:
        lag,lag_sha=prior_weight("r2_v3",seed,key)
        if seed==2021:
            anchor=base.checkpoint_for(ARCHIVE,d,h)
            anchor_sha=base.file_sha(anchor)
        else:
            anchor,anchor_sha=prior_weight("v0_mse",seed,key)
        record=base.read_json(prior.out_dir("r2_v3",seed,"full")/"validation"/(key+".json"))
        assert anchor_sha==record["anchor_sha256"],anchor
        return {"anchor":anchor,"lag":lag},{"anchor":anchor_sha,"lag":lag_sha}
    return {}, {}


def load_state(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def r2_fit(values):
    src=version(2)/"calibration.py"
    spec=importlib.util.spec_from_file_location("stage4_lag_calibration",src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows={name:(dict(row["stats"],windows=row["windows"],elements=row["elements"])
               if (row:=values.get(name)) else None) for name in ("early","late","full")}
    return module.fit_calibrator(rows)


class TemporalForecast(nn.Module):
    def __init__(self,core):
        super().__init__()
        self.core=core

    def forward(self,x):
        return self.core.predict_temporal(x)


class TimeFreqMix(nn.Module):
    def __init__(self,core,anchor,weights):
        super().__init__()
        self.core=core
        self.anchor=anchor
        self.wt,self.ws=weights

    def forward(self,x):
        if self.wt == 1.0:
            return self.core.predict_temporal(x)
        if self.ws == 1.0:
            return self.core.predict_spectral(x)
        a=self.anchor(x)
        y=a
        if self.wt:
            y=y+self.wt*(self.core.predict_temporal(x)-a)
        if self.ws:
            y=y+self.ws*(self.core.predict_spectral(x)-a)
        return y


def build(i,L,H,C,paths,digests,seed):
    model=base.load_model(version(i),L,H,C,"full")
    anchor=None
    if i==1:
        anchor=base.load_model(None,L,H,C,"full")
        anchor.load_state_dict(load_state(paths["baseline"]))
        anchor.requires_grad_(False)
        model.load_spectral(load_state(paths["spectral"]), source_seed=seed)
        anchor.cuda().eval()
    if i==2:
        model.load_archived(paths["lag"],paths["anchor"],checkpoint_sha256=digests["lag"],anchor_sha256=digests["anchor"])
    return model,anchor


def evaluation(model,values,case,L,H,batch,micro,past,future,phase):
    model.eval()
    lo,end=(case["val_end"],case["test_end"]) if phase=="test" else (case["train_end"],case["val_end"])
    sample=values[torch.arange(lo,lo+min(micro,end-H-lo+1),device="cuda")[:,None]+past]
    latency=base.latency(model,sample)
    del sample
    obs=full_metrics(model,base.loader(lo,end-H,batch),values,past,future,micro,False,False,None)
    return obs,latency


def train_case(args,i,label,case,d,h,series,values,code):
    key=f"{d}_{h}"
    val=metric_path(label,args.seed,"validation",key)
    if val.exists():
        rec=base.read_json(val)
        assert rec["code_sha256"]==code and rec["seed"]==args.seed
        if i!=2:
            assert base.file_sha(weight_path(label,args.seed,key))==rec["checkpoint_sha256"]
        print("SKIP",label,args.seed,key,flush=True)
        return

    current=require_capacity(args.gpu)
    torch.cuda.reset_peak_memory_stats()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    L,C=case["lookback"],series.shape[1]
    paths,digests=stage4_sources(i,args.seed,key,d,h)
    model,anchor=build(i,L,h,C,paths,digests,args.seed)
    batch,lr=base.opts(d,h)
    if i==3:
        model.calibrate(series[:case["train_end"]],batch)
    model.cuda()
    micro=min(batch,4) if C>=300 else batch
    past=torch.arange(-L,0,device="cuda")
    future=torch.arange(h,device="cuda")
    freq=diff=.01 if label=="r3_s11" else 0.
    start=time.perf_counter()
    peak=verify_process_memory()
    train_seconds,train_peak,epoch,hist,scales=0.,0.,None,[],[1.,1.]
    weight_sha=None
    if i!=2:
        working=TemporalForecast(model) if i==1 else model
        sf,sd=prior.loss_scales(values,case["train_end"],L,h,micro) if freq else (values.new_ones(()),values.new_ones(()))
        scales=[sf.item(),sd.item()]
        objective=prior.training_objective(working,SimpleNamespace(freq=freq,diff=diff),sf,sd)
        # Start the two loss arms from an identical loader RNG state after any construction/calibration.
        torch.manual_seed(args.seed)
        hist,epoch,peak=train_graph(working,values,case,h,batch,lr,micro,past,future,
                                  f"{label}/{args.seed}/{key}",args.gpu,objective)
        train_seconds=time.perf_counter()-start
        train_peak=torch.cuda.max_memory_allocated()/2**20
        w=weight_path(label,args.seed,key)
        w.parent.mkdir(parents=True,exist_ok=True)
        tmp=w.with_suffix(f".{os.getpid()}.tmp")
        torch.save(model.state_dict(),tmp)
        tmp.replace(w)
        weight_sha=base.file_sha(w)
        del working, objective, sf, sd
        torch.cuda.empty_cache()
    params=sum(p.numel() for p in model.parameters())
    tuned=sum(p.numel() for p in model.parameters() if p.requires_grad) if i!=2 else 0
    if anchor is not None:
        params+=sum(p.numel() for p in anchor.parameters())
    calibrate_start=time.perf_counter()
    model.eval()
    summary=observe(f"r{i}",model,anchor,values,case,L,h,batch,micro,past,future)
    weights=None
    trace=None
    if i==1:
        weights,trace=r1_fit(summary)
        chosen=TimeFreqMix(model,anchor,weights)
    elif i==2:
        weights,trace=r2_fit(summary)
        weights=float(weights)
        model.set_gain(weights)
        chosen=model
    else:
        chosen=model
    obs,latency=evaluation(chosen,values,case,L,h,batch,micro,past,future,"validation")
    if i==3:
        assert math.isclose(obs["MSE"],summary["full"]["stats"]["ee"],rel_tol=1e-6)
    elif i==1:
        t,s=weights
        a=summary["full"]["stats"]
        target=a["ee"]+2*(t*a["et"]+s*a["es"])+t*t*a["tt"]+2*t*s*a["ts"]+s*s*a["ss"]
        assert math.isclose(obs["MSE"],target,rel_tol=1e-5,abs_tol=1e-9)
    else:
        a=summary["full"]["stats"]
        target=a["ee"]+2*weights*a["ed"]+weights**2*a["dd"]
        assert math.isclose(obs["MSE"],target,rel_tol=1e-5,abs_tol=1e-9)
    record=dict(label=label,dataset=d,horizon=h,lookback=L,channels=C,seed=args.seed,
                gpu=args.gpu,gpu_free_at_start_mib=current["free_mib"],
                params=params,trainable_params=tuned,train_seconds=train_seconds,
                calibration_seconds=time.perf_counter()-calibrate_start,batch=batch,microbatch=micro,
                train_peak_mib=train_peak,physical_peak_mib=max(peak,verify_process_memory()),
                eval_peak_mib=torch.cuda.max_memory_allocated()/2**20,inference_ms_per_microbatch=latency,
                best_epoch=epoch,monitoring_mse=hist,summary=summary,gate=trace,weights=weights,
                source_checkpoint_sha256=digests,checkpoint_sha256=weight_sha,code_sha256=code,
                freq=freq,diff=diff,loss_scales=scales,**obs)
    base.write_json(val,record)
    print("DONE","validation",label,args.seed,key,obs["MSE"],obs["MAE"],flush=True)


def test_case(args,i,case,d,h,series,values,code,frozen):
    key=f"{d}_{h}"
    standard=STD_ARMS[i]
    p=metric_path(standard,args.seed,"test",key)
    if p.exists():
        existing=base.read_json(p)
        assert existing["sealed_validation_sha256"]==frozen["validation"]
        assert existing["code_sha256"]==code
        print("SKIP","test",standard,args.seed,key,flush=True)
        return
    assert frozen["code"]==code
    val=metric_path(standard,args.seed,"validation",key)
    assert base.file_sha(val)==frozen["validation"]
    record=base.read_json(val)
    label=frozen["arm"]
    current=require_capacity(args.gpu)
    paths,digests=stage4_sources(i,args.seed,key,d,h)
    assert digests==frozen["source"]
    L,C=case["lookback"],series.shape[1]
    torch.cuda.reset_peak_memory_stats()
    model,anchor=build(i,L,h,C,paths,digests,args.seed)
    if i!=2:
        w=weight_path(label,args.seed,key)
        assert base.file_sha(w)==frozen["checkpoint"]
        model.load_state_dict(load_state(w))
    elif frozen["checkpoint"] is not None:
        raise ValueError("Route 2 should reuse the sealed lag and anchor weights")
    assert record["weights"]==frozen["weights"]
    model.cuda().eval()
    if i==1:
        model=TimeFreqMix(model,anchor,record["weights"])
    if i==2:
        model.set_gain(record["weights"])
    batch,micro=record["batch"],record["microbatch"]
    past=torch.arange(-L,0,device="cuda")
    future=torch.arange(h,device="cuda")
    obs,latency=evaluation(model,values,case,L,h,batch,micro,past,future,"test")
    excluded={"summary","MSE","MAE","windows","inference_ms_per_microbatch","physical_peak_mib","eval_peak_mib",
              "gpu","gpu_free_at_start_mib"}
    result={k:v for k,v in record.items() if k not in excluded}
    result.update(obs,arm=label,gpu=args.gpu,gpu_free_at_start_mib=current["free_mib"],
                  physical_peak_mib=max(record["physical_peak_mib"],verify_process_memory()),
                  eval_peak_mib=torch.cuda.max_memory_allocated()/2**20,inference_ms_per_microbatch=latency,
                  sealed_validation_sha256=frozen["validation"])
    base.write_json(p,result)
    print("DONE","test",standard,args.seed,key,obs["MSE"],obs["MAE"],flush=True)


def freeze(write):
    contract=base.read_json(SHARED/"data_contract.json")
    if write:
        assert not RELEASE.exists()
        assert not list(RUNS.glob("*/seed*/test/*.json"))
    planned=[]
    missing=[]
    for i in DESIGNS:
        for seed in (2021,2022,2023):
            for key in sorted(required(contract,seed)):
                files={l:metric_path(l,seed,"validation",key) for l in TRAIN_ARMS[i]}
                if not all(p.is_file() for p in files.values()):
                    missing+=[f"{l}/{seed}/{key}" for l,p in files.items() if not p.exists()]
                else:
                    planned.append((i,seed,key,files))
    if missing:
        print(json.dumps({"complete_policies":len(planned),"missing":len(missing),"examples":missing[:15]}))
        return False
    ids={i:identity(i) for i in DESIGNS}
    results={}
    for i,seed,key,files in planned:
        d,h0=key.rsplit("_",1)
        h=int(h0)
        _,digests=stage4_sources(i,seed,key,d,h)
        vals={l:base.read_json(p) for l,p in files.items()}
        for label,v in vals.items():
            c=contract[d]
            assert v["windows"]==c["val_end"]-c["train_end"]-h+1
            assert v["seed"]==seed and v["code_sha256"]==ids[i]
            assert v["gpu"] in (2,3) and v["gpu_free_at_start_mib"]>=8000 and v["physical_peak_mib"]<2048
            assert v["source_checkpoint_sha256"]==digests
            if i!=2:
                assert v["checkpoint_sha256"]==base.file_sha(weight_path(label,seed,key))
        if i==3:
            arm,reason=r3_choose(vals["r3_mse"],vals["r3_s11"])
            final=dict(vals[arm],label=STD_ARMS[i],arm=arm,selection=reason)
            destination=metric_path(STD_ARMS[i],seed,"validation",key)
            if write:
                base.write_json(destination,final)
        else:
            arm=STD_ARMS[i]
            destination=files[arm]
            final=vals[arm]
        results[f"{i}/{seed}/{key}"]=dict(arm=arm,code=ids[i],checkpoint=final["checkpoint_sha256"],
                       validation=base.file_sha(destination) if write else None,
                       inputs={l:base.file_sha(p) for l,p in files.items()},
                       candidate_weights={l:v["checkpoint_sha256"] for l,v in vals.items()},
                       source=digests,weights=final["weights"])
    assert len(results)==252
    selected=sum(r["arm"]=="r3_s11" for r in results.values())
    if write:
        from datetime import datetime, timezone
        docs={str(i):base.file_sha(route_dir(i)/"docs"/"04_v4终局融合突破与全链路总结.md") for i in DESIGNS}
        base.write_json(RELEASE,dict(utc=datetime.now(timezone.utc).isoformat(),records=results,
                       design_sha256=base.file_sha(DESIGN),reporting_validation_sha256=docs))
    print(json.dumps(dict(complete_policies=len(results),validation_arms=sum(len(x[3]) for x in planned),
                          structured_selected=selected,released=write)))
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train","test","check","release"))
    p.add_argument("--route",type=int,choices=(1,2,3))
    p.add_argument("--arm")
    p.add_argument("--seed",type=int,choices=(2021,2022,2023))
    p.add_argument("--gpu",type=int,choices=(2,3))
    p.add_argument("--cases",nargs="+")
    args=p.parse_args()
    if args.phase in ("check","release"):
        raise SystemExit(0 if freeze(args.phase=="release") else 3)
    if None in (args.route,args.seed,args.gpu):
        p.error("route, seed and gpu required")
    i=args.route
    label=args.arm or STD_ARMS[i]
    if args.phase=="train" and label not in TRAIN_ARMS[i]:
        p.error("Unknown training arm")
    if args.phase=="test" and label!=STD_ARMS[i]:
        p.error("Testing only supports the released version")
    if args.phase=="train" and RELEASE.exists():
        p.error("Stage 4 already released")
    code=identity(i)
    contract=base.read_json(SHARED/"data_contract.json")
    keys=required(contract,args.seed)
    if args.cases:
        selected={s.replace(":","_") for s in args.cases}
        if not selected or not selected<=keys:
            p.error("Case outside the prescribed coverage")
        keys=selected
    sealed=base.read_json(RELEASE)["records"] if args.phase=="test" else None
    if sealed is not None:
        assert all(sealed[f"{i}/{args.seed}/{k}"]["code"]==code for k in keys)
    require_capacity(args.gpu)
    check_binding(args.gpu,torch)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for d,case in contract.items():
        horizons=[h for h in case["horizons"] if f"{d}_{h}" in keys]
        if not horizons:
            continue
        series=base.series(case,args.phase)
        values=series.cuda()
        lockdir=arm_dir(label,args.seed)/".locks"
        lockdir.mkdir(parents=True,exist_ok=True)
        for h in horizons:
            with (lockdir/f"{args.phase}_{d}_{h}.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if args.phase=="train":
                    train_case(args,i,label,case,d,h,series,values,code)
                else:
                    test_case(args,i,case,d,h,series,values,code,sealed[f"{i}/{args.seed}/{d}_{h}"])
            torch.cuda.empty_cache()
        del values


if __name__=="__main__":
    main()
