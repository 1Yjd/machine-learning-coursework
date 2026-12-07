"""Two-stage validation-locked experiment with low-dimensional residual regression."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from run_main_table import ROOT, REPO, OUT, Model, settings, load_series
from run_phase_calibration import DEST, PERIOD, history_features

RESULT = ROOT / "structured_forecast"
ANCHORS = ("dlinear", "level", "season")
METHODS = ["base","previous"] + [f"{a}_{kind}" for a in ANCHORS for kind in ("shared","partial")]


def feature_matrix(x):
    """x [origins, history, channels]. Pooled means and recent deviations."""
    level = x[:,-8:].mean(1)
    centered = x - level[:,None]
    L = x.shape[1]
    edges = np.linspace(0,L,25,dtype=int)
    features = [centered[:,a:b].mean(1) for a,b in zip(edges[:-1],edges[1:])]
    features.extend(centered[:,-i] for i in (1,2,3,4,6,8,12,16,24,32))
    features.append(torch.ones_like(level))
    return torch.stack(features,dim=-1).transpose(0,1).contiguous(), level


def components(series,t,c,period,model):
    device=series.device
    x=series[t[:,None]+torch.arange(-c.seq_len,0,device=device)]
    features,level=feature_matrix(x)
    k=torch.arange(c.pred_len,device=device)
    cycles=min(3,c.seq_len//period)
    profiles=x[:,-cycles*period:].reshape(len(t),cycles,period,-1).mean(1)
    seasonal=profiles[:,k%period] - profiles.mean(1,keepdim=True) + level[:,None]
    anchors=(model(x),level[:,None],seasonal)
    return features,anchors


def ridge(xx,xy):
    regularizer=.03*xx.diagonal(dim1=-2,dim2=-1).clamp_min(1e-3)
    return torch.linalg.solve(xx+torch.diag_embed(regularizer),xy)


def learn(data,c,end,period,model):
    L,H,C=c.seq_len,c.pred_len,c.enc_in
    device=data.device
    n=end-H-L+1
    k=torch.arange(H,device=device)
    all_xx,all_xy=[],[]
    for s in data[:end].split(12,dim=1):
        xx=xy=None
        for t in torch.arange(L,end-H+1,device=device).split(192):
            f,anchors=components(s,t,c,period,model)
            y=s[t[:,None]+k]
            err=torch.cat([(y-a).permute(2,0,1) for a in anchors],dim=2)
            gram=torch.bmm(f.transpose(1,2),f).double()
            cross=torch.bmm(f.transpose(1,2),err).double()
            if xx is None: xx,xy=gram,cross
            else: xx.add_(gram); xy.add_(cross)
        all_xx.append((xx/n).cpu())
        all_xy.append((xy/n).cpu())
    xx,xy=torch.cat(all_xx),torch.cat(all_xy)
    shared=ridge(xx.mean(0),xy.mean(0)).float()
    local=ridge(xx,xy).float()
    return {"shared":shared,"partial":.5*(local+shared)}


def load_model(name,c):
    model=Model(c).cuda().eval()
    path=(next((REPO/"checkpoints").glob(f"ETTh1_336_{c.pred_len}_*/checkpoint.pth"))
          if name=="etth1" else OUT/f"{name}_{c.pred_len}"/"checkpoint.pth")
    model.load_state_dict(torch.load(path,weights_only=True))
    return model


def score(data,c,start,end,period,model,weights,previous,methods,blend_with=None):
    """Split by forecast origin for validation stability. All targets lie in [start,end)."""
    h=c.pred_len
    k=torch.arange(h,device=data.device)
    n=end-h+1-start
    cuts=(0,n//2,n)
    total=np.zeros((2,len(methods),2))
    ref_method=previous["chosen"]
    for j in range(0,c.enc_in,8):
        s=data[:,j:j+8]
        origins=torch.arange(start,end-h+1,device=data.device)
        if ("previous" in methods or blend_with is not None) and ref_method!="base":
            w,p=previous["width"],previous["period"]
            first=start-h-max(w,3*p)
            grid=torch.arange(first,end-h+1,device=data.device)
            hist=torch.arange(-c.seq_len,0,device=data.device)
            raw=torch.cat([model(s[t[:,None]+hist]) for t in grid.split(128)])
            error=s[grid[:,None]+k]-raw
            recent,phase=history_features(error,origins-first,p,w)
            g=previous["weights"][ref_method][:,:,j:j+s.shape[1]].cuda()
            old=(g[0]*(phase if ref_method=="phase" else recent))
            if ref_method=="joint": old+=g[1]*phase
            del raw,error,recent,phase
        for segment,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            for t in origins[a:b].split(128):
                x,anchors=components(s,t,c,period,model)
                truth=s[t[:,None]+k]
                for mi,requested in enumerate(methods):
                    method=blend_with if requested=="blend" else requested
                    if method=="base": pred=anchors[0]
                    elif method=="previous":
                        pred=anchors[0] if ref_method=="base" else anchors[0]+old[t-start]
                    else:
                        anchor,kind=method.split("_")
                        pos=ANCHORS.index(anchor)
                        coef=weights[kind][...,pos*h:(pos+1)*h]
                        if kind=="partial": coef=coef[j:j+s.shape[1]]
                        adjustment=(x@coef.to(x.device)).permute(1,2,0)
                        pred=anchors[pos]+adjustment
                    if requested=="blend":
                        incumbent=anchors[0] if ref_method=="base" else anchors[0]+old[t-start]
                        pred=(pred+incumbent)*.5
                    difference=(pred-truth).double()
                    total[segment,mi]+=[difference.square().sum().item(),difference.abs().sum().item()]
    size=np.diff(cuts)*h*c.enc_in
    halves=total/size[:,None,None]
    overall=total.sum(0)/size.sum()
    return halves,overall


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def execute(stage):
    RESULT.mkdir(exist_ok=True)
    phase=0 if stage=="fit" else 1
    manifest=RESULT/"locked_choices.json"
    if phase:
        choices=json.loads(manifest.read_text())
        assert len(choices)==36
        assert all((RESULT/f"{key}.pt").is_file() for key in choices)
    else:
        choices={}
    rows=[]
    references=pd.read_csv(DEST/"results.csv").query("method=='selected'").set_index(["dataset","horizon"])
    for name,period in PERIOD.items():
        configs=list(settings(name))
        series,ends=load_series(configs[0])
        for c in configs:
            h=c.pred_len
            key=f"{name}_{h}"
            model=load_model(name,c)
            old=torch.load(DEST/f"{key}.pt",map_location="cpu",weights_only=True)
            path=RESULT/f"{key}.pt"
            if not phase:
                weights=learn(series,c,ends[0],period,model)
                torch.save(weights,path)
                methods=METHODS
            else:
                assert choices[key]["sha256"]==digest(path)
                weights=torch.load(path,map_location="cpu",weights_only=True)
                methods=list(dict.fromkeys(["base","previous",choices[key]["method"]]))
            halves,overall=score(series,c,ends[phase],ends[phase+1],period,model,weights,old,methods)
            column="test" if phase else "val"
            ref=references.loc[(name,h)]
            np.testing.assert_allclose(overall[1],[ref[column+"_mse"],ref[column+"_mae"]],atol=3e-5,rtol=0)
            if not phase:
                worst=(halves[:,:,0]/halves[:,0:1,0]).max(0)
                eligible=np.where(worst<.995)[0]
                i=min(eligible,key=lambda n:worst[n]) if len(eligible) else 0
                choices[key]=dict(method=methods[i],worst_ratio=float(worst[i]),sha256=digest(path))
            for i,m in enumerate(methods):
                rows.append(dict(dataset=name,horizon=h,method=m,chosen=choices[key]["method"],
                                 mse=overall[i,0],mae=overall[i,1],first_mse=halves[0,i,0],last_mse=halves[1,i,0]))
            print(stage,key,choices[key]["method"],flush=True)
    pd.DataFrame(rows).to_csv(RESULT/f"{stage}.csv",index=False)
    if not phase:
        temp=manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(choices,indent=2))
        temp.replace(manifest)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    execute(parser.parse_args().stage)

