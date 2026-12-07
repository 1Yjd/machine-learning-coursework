"""Strict chronological Stage 3 training and locked evaluation."""
import argparse
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import stage2_runner as base
from probe_cuda import check_binding, require_capacity, verify_process_memory
from stage3_graph_training import train_graph
from stage3_metrics import full_metrics

SHARED, ROOT, ARCHIVE = base.SHARED, base.ROOT, base.ARCHIVE
RUNS = SHARED / "stage3_runs"
VERSIONS = {"r1":(1,"v3_coherence_decomp"),"r2":(2,"v3_lag_stabilized"),"r3":(3,"v3_orthogonal_decorrelated")}
REPS=("etth1","etth2","ettm2","electricity","weather","exchange_rate")


def version_dir(method):
    if method=="dlinear":
        return None
    i,name=VERSIONS[method]
    route,=ROOT.glob(f"0{i}_路线*")
    return route/"versions"/name


def identity(args):
    digest=hashlib.sha256()
    for name in ("stage3_runner.py","stage3_graph_training.py","stage3_metrics.py","stage2_runner.py"):
        digest.update((SHARED/name).read_bytes())
    src=version_dir(args.method)
    if src:
        for path in sorted(src.glob("*")):
            if path.is_file() and path.suffix in (".py",".json"):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    elif args.method=="dlinear":
        digest.update((ARCHIVE/"LTSF-Linear/models/DLinear.py").read_bytes())
    digest.update(json.dumps([args.method,args.variant,args.seed,args.freq,args.diff]).encode())
    return digest.hexdigest()


def out_dir(label,seed,variant):
    return RUNS/label/f"seed{seed}"/variant


def spectral_mean(error):
    horizon=error.shape[1]
    amp=torch.fft.rfft(error.transpose(1,2).contiguous(),norm="ortho").abs()
    pairs=amp[...,1:-1] if horizon%2==0 else amp[...,1:]
    return (amp.sum()+pairs.sum())/error.numel()


@torch.no_grad()
def loss_scales(values,end,lookback,horizon,micro):
    starts=torch.linspace(lookback,end-horizon,min(128,end-horizon-lookback+1),
                         device=values.device).long()
    future=torch.arange(horizon,device=values.device)
    sf=values.new_zeros(())
    sd=values.new_zeros(())
    for group in starts.split(micro):
        y=values[group[:,None]+future]
        sf+=spectral_mean(y)*len(group)
        sd+=y.diff(dim=1).abs().mean()*len(group)
    return (sf/len(starts)).clamp_min(1e-3),(sd/len(starts)).clamp_min(1e-3)


def training_objective(model,args,sf,sd):
    n_penalty=len(inspect.signature(model.training_penalty).parameters) if hasattr(model,"training_penalty") else 0
    combined=hasattr(model,"training_step")
    def evaluate(x,y):
        if combined:
            prediction,penalty=model.training_step(x,y)
        else:
            prediction=model(x)
            penalty=model.training_penalty(x,y) if n_penalty==2 else (model.training_penalty(x) if n_penalty else 0.0)
        error=prediction-y
        term=error.square().mean()+penalty
        if args.freq:
            term=term+args.freq*spectral_mean(error)/sf
        if args.diff:
            term=term+args.diff*error.diff(dim=1).abs().mean()/sd
        return term
    return evaluate


def matched_anchor(args,dataset,horizon):
    if args.seed == 2021:
        checkpoint=base.checkpoint_for(ARCHIVE,dataset,horizon)
    else:
        path=out_dir("v0_mse",args.seed,"full")
        key=f"{dataset}_{horizon}"
        checkpoint=path/"weights"/f"{key}.pt"
        record=base.read_json(path/"validation"/f"{key}.json")
        if record["checkpoint_sha256"]!=base.file_sha(checkpoint):
            raise RuntimeError("Seed-matched baseline changed")
    return checkpoint


def evaluate_case(args, case, dataset, horizon, raw, values, code_sha, release):
    key=f"{dataset}_{horizon}"
    out=out_dir(args.label,args.seed,args.variant)
    checkpoint=out/"weights"/f"{key}.pt"
    val_file=out/"validation"/f"{key}.json"
    metric_file=out/("test" if args.phase=="test" else "validation")/f"{key}.json"
    if metric_file.exists():
        r=base.read_json(metric_file)
        if r["code_sha256"]!=code_sha or r["checkpoint_sha256"]!=base.file_sha(checkpoint):
            raise RuntimeError(f"Existing locked artifact differs: {metric_file}")
        print("SKIP",args.label,args.seed,args.variant,key,flush=True)
        return
    current=require_capacity(args.gpu)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    lookback=case["lookback"]
    batch,lr=base.opts(dataset,horizon)
    channels=raw.shape[1]
    if channels>=300:
        micro=min(batch,4 if args.method in ("r1","r2","r3") else 8)
    else:
        micro=batch
    past=torch.arange(-lookback,0,device="cuda")
    future=torch.arange(horizon,device="cuda")
    model=base.load_model(version_dir(args.method),lookback,horizon,channels,args.variant)
    anchor_sha=None
    if args.phase=="test":
        v=base.read_json(val_file)
        frozen=release[f"{args.label}/{args.seed}/{args.variant}/{key}"]
        check=(code_sha,base.file_sha(checkpoint),base.file_sha(val_file))
        if check!=(frozen["code"],frozen["checkpoint"],frozen["validation"]):
            raise RuntimeError(f"Test release mismatch: {key}")
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        hist=v["monitoring_mse"]
        best_epoch=v["best_epoch"]
        train_seconds=v["train_seconds"]
        train_peak=v["train_peak_mib"]
        prior_peak=v["physical_peak_mib"]
        sf_value,sd_value=v["loss_scales"]
        anchor_sha=v["anchor_sha256"]
        model=model.cuda()
    else:
        start_time=time.perf_counter()
        if hasattr(model,"anchor_dlinear"):
            anchor=matched_anchor(args,dataset,horizon)
            anchor_sha=base.file_sha(anchor)
            model.anchor_dlinear(torch.load(anchor,map_location="cpu",weights_only=True))
        if hasattr(model,"calibrate"):
            model.calibrate(raw[:case["train_end"]],batch)
        model=model.cuda()
        if args.freq or args.diff:
            sf,sd=loss_scales(values,case["train_end"],lookback,horizon,micro)
        else:
            sf=sd=values.new_ones(())
        objective=training_objective(model,args,sf,sd)
        sf_value,sd_value=sf.item(),sd.item()
        example=values[torch.arange(lookback,lookback+micro,device="cuda")[:,None]+past]
        model.eval()
        base.latency(model,example)
        del example
        hist,best_epoch,prior_peak=train_graph(model,values,case,horizon,batch,lr,micro,past,
                                               future,f"{args.label}/{args.seed}/{args.variant}/{key}",args.gpu,objective)
        torch.cuda.synchronize()
        train_seconds=time.perf_counter()-start_time
        train_peak=torch.cuda.max_memory_allocated()/2**20
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        temp=checkpoint.with_suffix(f".{os.getpid()}.tmp")
        torch.save(model.state_dict(),temp)
        temp.replace(checkpoint)
        torch.cuda.empty_cache()
    model.eval()
    first=case["val_end"] if args.phase=="test" else case["train_end"]
    end=case["test_end"] if args.phase=="test" else case["val_end"]
    origins=torch.arange(first,first+min(micro,end-horizon-first+1),device="cuda")
    x=values[origins[:,None]+past]
    latency=base.latency(model,x)
    del x
    diagnostics=args.phase=="train"
    q=base.thresholds(values,case,micro,past) if diagnostics else None
    obs=full_metrics(model,base.loader(first,end-horizon,batch),values,past,future,micro,diagnostics,args.method in ("r1","r3","dlinear"),q)
    record=dict(label=args.label,method=args.method,variant=args.variant,dataset=dataset,horizon=horizon,
                lookback=lookback,seed=args.seed,channels=channels,batch=batch,microbatch=micro,
                params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                anchor_sha256=anchor_sha,code_sha256=code_sha,checkpoint_sha256=base.file_sha(checkpoint),
                freq=args.freq,diff=args.diff,loss_scales=[sf_value,sd_value],monitoring_mse=hist,
                best_epoch=best_epoch,train_seconds=train_seconds,train_peak_mib=train_peak,
                physical_peak_mib=max(prior_peak,verify_process_memory()),
                inference_ms_per_microbatch=latency,grad_objective="cuda_graph",
                eval_peak_mib=torch.cuda.max_memory_allocated()/2**20,gpu=args.gpu,
                gpu_free_at_start_mib=current["free_mib"],**obs)
    base.write_json(metric_file,record)
    print("DONE",args.phase,args.label,args.seed,args.variant,key,obs["MSE"],obs["MAE"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train","test"))
    p.add_argument("--method",required=True,choices=("dlinear","r1","r2","r3"))
    p.add_argument("--label",required=True)
    p.add_argument("--variant",default="full")
    p.add_argument("--seed",type=int,choices=(2021,2022,2023),default=2021)
    p.add_argument("--freq",type=float,default=0.)
    p.add_argument("--diff",type=float,default=0.)
    p.add_argument("--gpu",type=int,choices=(2,3),required=True)
    p.add_argument("--datasets",nargs="+")
    p.add_argument("--horizons",nargs="+",type=int)
    p.add_argument("--cases",nargs="+")
    args=p.parse_args()
    if any(not s.replace("_","").isalnum() for s in (args.label,args.variant)):
        p.error("Illegal label or variant")
    if not all(0<=k<=.1 for k in (args.freq,args.diff)):
        p.error("Invalid structural loss weight")
    code_sha=identity(args)
    contract=base.read_json(SHARED/"data_contract.json")
    release=base.read_json(SHARED/"stage3_release.json")["records"] if args.phase=="test" else None
    require_capacity(args.gpu)
    check_binding(args.gpu,torch)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for dataset in args.datasets or contract:
        case=contract[dataset]
        horizons=[h for h in case["horizons"] if (not args.horizons or h in args.horizons)
                  and (not args.cases or f"{dataset}:{h}" in args.cases)]
        if not horizons:
            continue
        if release is not None:
            for h in horizons:
                if f"{args.label}/{args.seed}/{args.variant}/{dataset}_{h}" not in release:
                    raise ValueError("Test scope missing from release")
        raw=base.series(case,args.phase)
        values=raw.cuda()
        locks=out_dir(args.label,args.seed,args.variant)/".locks"
        locks.mkdir(parents=True,exist_ok=True)
        for horizon in horizons:
            with (locks/f"{args.phase}_{dataset}_{horizon}.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                evaluate_case(args,case,dataset,horizon,raw,values,code_sha,release)
        del values
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
