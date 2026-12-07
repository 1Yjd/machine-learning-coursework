"""Train, load, forecast, or verify the final submission models."""
import argparse
import importlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import benchmark as b
from calibration import observe, r1_fit, r3_choose
from device import check_binding, require_capacity, verify_process_memory
from forecasts import TemporalForecast, TimeFreqMix
from training import loss_scales, training_objective, train_graph

ROUTES=("v0","1","2","3")


def load_state(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def config():
    return b.read_json(b.SHARED/"data_contract.json"),b.read_json(b.SHARED/"checkpoints.json")["runs"]


def definition(index,route,seed,key):
    paths=index[route][f"{seed}/{key}"]
    record=b.read_json(b.ROOT/paths["record"])
    return paths,record


def load_final(index,route,seed,key,device):
    paths,r=definition(index,route,seed,key)
    spec=r["test"]
    model=b.load_model(route,spec["lookback"],spec["horizon"],spec["channels"])
    state=load_state(b.ROOT/paths["weight"])
    if route=="2":
        model.load_network(state).set_gain(r["gain"])
    else:
        model.load_state_dict(state,strict=True)
    if route=="1":
        source,_=definition(index,"v0",seed,key)
        anchor=b.load_model("v0",spec["lookback"],spec["horizon"],spec["channels"])
        anchor.load_state_dict(load_state(b.ROOT/source["weight"]),strict=True)
        model=TimeFreqMix(model,anchor,r["mixture"])
    return model.to(device).eval(),r


@torch.inference_mode()
def evaluate(model,values,lo,hi,lookback,horizon,batch,micro):
    dev=values.device
    past=torch.arange(-lookback,0,device=dev)
    future=torch.arange(horizon,device=dev)
    total=torch.zeros(2,dtype=torch.float64,device=dev)
    n=0
    for origin in b.loader(lo,hi,batch):
        for a in origin.to(dev).split(micro):
            y=values[a[:,None]+future]
            x=values[a[:,None]+past]
            err=model(x)-y
            total[0]+=err.square().sum(dtype=torch.float64)
            total[1]+=err.abs().sum(dtype=torch.float64)
            n+=a.numel()
    return dict(zip(("MSE","MAE"),(total/(n*horizon*values.shape[-1])).tolist()),windows=n)


def setup(gpu):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if gpu is None:
        return torch.device("cpu")
    require_capacity(gpu)
    check_binding(gpu,torch)
    return torch.device("cuda")


def planned(args,index):
    for route in args.route or ROUTES:
        for address in index[route]:
            n,key=address.split("/")
            seed=int(n)
            if args.seed and seed not in args.seed:
                continue
            if args.cases and key not in {s.replace(":","_") for s in args.cases}:
                continue
            yield route,seed,key


def verify(args,contract,index,device):
    routes=list(planned(args,index))
    assert routes,"No matching evaluations"
    results=[]
    for d,case in contract.items():
        selected=[(route,seed,key) for route,seed,key in routes if key.rsplit("_",1)[0]==d]
        if not selected:
            continue
        values=b.series(case,args.split).to(device)
        lo,last=(case["train_end"],case["val_end"]) if args.split=="validation" else (case["val_end"],case["test_end"])
        for route,seed,key in selected:
            if args.gpu is not None:
                require_capacity(args.gpu)
            m,r=load_final(index,route,seed,key,device)
            target=r[args.split]
            H,L=target["horizon"],target["lookback"]
            got=evaluate(m,values,lo,last-H,L,H,target["batch"],target["microbatch"])
            assert got["windows"]==target["windows"],(route,seed,key,got,target)
            delta={k:abs(got[k]-target[k]) for k in ("MSE","MAE")}
            assert max(delta.values())<=args.atol,(route,seed,key,got,target,delta)
            peak=verify_process_memory() if args.gpu is not None else None
            results.append(dict(route=route,seed=seed,case=key,split=args.split,peak_mib=peak,
                                measured=got,expected={m:target[m] for m in delta},absolute_error=delta))
            print(route,seed,key,args.split,got["MSE"],got["MAE"],flush=True)
            del m
        del values
        if args.gpu is not None:
            torch.cuda.empty_cache()
    return results


def fit_forecast(args,contract,index,device):
    if args.gpu is None or not args.output:
        raise ValueError("Training requires a GPU and a separate output directory")
    route,seed,key=args.route[0],args.seed[0],args.cases[0].replace(":","_")
    d,h=key.rsplit("_",1)
    H=int(h)
    case=contract[d]
    L=case["lookback"]
    series=b.series(case,"validation")
    values=series.to(device)
    batch,lr=b.opts(d,H)
    micro=min(batch,4 if route!="v0" else 8) if values.shape[1]>=300 else batch
    past=torch.arange(-L,0,device=device)
    future=torch.arange(H,device=device)
    anchor=None
    training_options=(("mse",0.,0.),("structured",.01,.01)) if route=="3" else (("mse",0.,0.),)
    trained={}
    for arm,freq,diff in training_options:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if route=="2":
            net,_=load_final(index,route,seed,key,device)
            anchor=None
        else:
            net=b.load_model(route,L,H,series.shape[1])
        if route=="1":
            archived,_=definition(index,route,seed,key)
            state=load_state(b.ROOT/archived["weight"])
            prefix="spectral_model."
            spec={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
            net.load_spectral(spec,source_seed=seed)
            clean,_=definition(index,"v0",seed,key)
            anchor=b.load_model("v0",L,H,series.shape[1])
            anchor.load_state_dict(load_state(b.ROOT/clean["weight"]))
            anchor.to(device).eval().requires_grad_(False)
        if route=="3":
            net.calibrate(series[:case["train_end"]],batch)
        net.to(device)
        if route!="2":
            worker=TemporalForecast(net) if route=="1" else net
            sf,sd=loss_scales(values,case["train_end"],L,H,micro) if freq else (values.new_ones(()),values.new_ones(()))
            objective=training_objective(worker,SimpleNamespace(freq=freq,diff=diff),sf,sd)
            torch.manual_seed(seed)
            history,epoch,_=train_graph(worker,values,case,H,batch,lr,micro,past,future,
                                        f"{route}/{seed}/{key}/{arm}",args.gpu,objective)
            del worker,objective
        else:
            history,epoch=[],None
        net.eval()
        info=dict(monitoring_mse=history,best_epoch=epoch)
        if route!="v0":
            info["summary"]=observe("r"+route,net,anchor,values,case,L,H,batch,micro,past,future)
        trained[arm]=(net,info)
    policy={}
    if route=="3":
        names={"r3_mse":"mse","r3_s11":"structured"}
        chosen,reason=r3_choose(trained["mse"][1],trained["structured"][1])
        net,info=trained[names[chosen]]
        policy=dict(objective=names[chosen],gate=reason)
    else:
        net,info=trained["mse"]
    if route=="1":
        weights,reason=r1_fit(info["summary"])
        policy=dict(mixture=weights,gate=reason)
        prediction=TimeFreqMix(net,anchor,weights)
    elif route=="2":
        fit=importlib.import_module("forecast_route_2.calibration").fit_calibrator
        rows={n:dict(s["stats"],windows=s["windows"],elements=s["elements"])
              for n,s in info["summary"].items()}
        gain,reason=fit(rows)
        net.set_gain(gain)
        policy=dict(gain=gain,gate=reason)
        prediction=net
    else:
        prediction=net
    lo,last=case["train_end"],case["val_end"]
    metrics=evaluate(prediction,values,lo,last-H,L,H,batch,micro)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    state=net.net.state_dict() if route=="2" else net.state_dict()
    torch.save(state,out/"model.pt")
    return dict(route=route,seed=seed,case=key,validation=metrics,**policy,**info)


def main(default_route=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("evaluate","train","predict"))
    p.add_argument("--route",nargs="+",choices=ROUTES,default=[default_route] if default_route else None)
    p.add_argument("--gpu",type=int,choices=(2,3))
    p.add_argument("--seed",nargs="+",type=int,choices=(2021,2022,2023))
    p.add_argument("--cases",nargs="+",metavar="DATASET:H")
    p.add_argument("--split",choices=("validation","test"),default="test")
    p.add_argument("--atol",type=float,default=3e-5)
    p.add_argument("--output",type=Path)
    p.add_argument("--input",type=Path)
    a=p.parse_args()
    if a.action!="evaluate" and not all(x and len(x)==1 for x in (a.route,a.seed,a.cases)):
        p.error("Supply one route, one seed and one dataset:horizon")
    contract,index=config()
    device=setup(a.gpu)
    if a.action=="evaluate":
        result=verify(a,contract,index,device)
    elif a.action=="train":
        result=fit_forecast(a,contract,index,device)
        a.output=a.output/"validation.json"
    else:
        if a.input is None or a.output is None:
            p.error("Prediction expects standardized input and output .npy files")
        model,_=load_final(index,a.route[0],a.seed[0],a.cases[0].replace(":","_"),device)
        with torch.inference_mode():
            x=torch.from_numpy(np.load(a.input,allow_pickle=False)).to(device=device,dtype=torch.float32)
            y=model(x).cpu().numpy()
        np.save(a.output,y,allow_pickle=False)
        return
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
