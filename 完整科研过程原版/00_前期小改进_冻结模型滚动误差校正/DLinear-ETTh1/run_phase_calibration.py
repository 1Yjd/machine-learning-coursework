"""Frozen DLinear: rolling-origin calibration using matured, phase-aligned errors."""
from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from run_main_table import ROOT, REPO, OUT, Model, load_series, settings

PERIOD = dict(etth1=24, etth2=24, ettm1=96, ettm2=96, electricity=24,
              traffic=24, weather=144, exchange_rate=5, ili=52)
METHODS = ("base", "persistence", "bias", "unit_recent", "recent", "phase", "joint")
DEST = ROOT / "phase_calibration"


def history_features(errors, origins, period, width):
    """errors[j,k] is first known at j+k. Origin i observes up to i-1."""
    h = torch.arange(errors.shape[1],device=errors.device)
    last = origins[:,None] - h - 1
    if last.min() < max(width-1,3*period-1):
        raise ValueError("Insufficient history")
    prefix = torch.nn.functional.pad(errors.cumsum(0,dtype=torch.float64),(0,0,0,0,1,0))
    recent = ((prefix[last+1,h] - prefix[last+1-width,h])/width).float()
    lag = period - (h % period)
    same_phase = sum(errors[origins[:,None]-h-lag-j*period,h] for j in range(3))/3
    return recent,same_phase


def fit(r,p,y):
    """Per-channel ridge on four contiguous horizon bands. Nonnegative gains <= 1."""
    rows = {m:[] for m in ("bias","recent","phase","joint")}
    for a,b in zip(np.linspace(0,y.shape[1],5,dtype=int)[:-1],
                   np.linspace(0,y.shape[1],5,dtype=int)[1:]):
        x,z,t = [v[:,a:b].double() for v in (r,p,y)]
        mean=lambda v:v.mean((0,1))
        ridge=.05*mean(t*t)+1e-10
        xx,zz,xz=mean(x*x)+ridge,mean(z*z)+ridge,mean(x*z)
        xy,zy=mean(x*t),mean(z*t)
        gx,gz=(xy/xx).clamp(0,1),(zy/zz).clamp(0,1)
        # Solve box-constrained two-dimensional least squares by evaluating
        # the unconstrained stationary point and the minima on all four edges.
        det=xx*zz-xz.square()
        ax=(xy*zz-zy*xz)/det
        az=(zy*xx-xy*xz)/det
        zero,one=torch.zeros_like(gx),torch.ones_like(gx)
        pairs=[(ax,az),(zero,gz),(one,((zy-xz)/zz).clamp(0,1)),
               (gx,zero),(((xy-xz)/xx).clamp(0,1),one)]
        u,v=[torch.stack(items) for items in zip(*pairs)]
        cost=xx*u*u+zz*v*v+2*xz*u*v-2*(xy*u+zy*v)
        idx=cost.masked_fill((u<0)|(u>1)|(v<0)|(v>1),float("inf")).argmin(0,keepdim=True)
        for m,vec in dict(bias=mean(t)[None],recent=gx[None],phase=gz[None],
                          joint=torch.cat((u.gather(0,idx),v.gather(0,idx)))).items():
            rows[m].append(vec[:,None,:].expand(-1,b-a,-1).float())
    return {m:torch.cat(v,1) for m,v in rows.items()}


@torch.inference_mode()
def experiment(name,c,data,ends,reference,checkpoint=None,dest=DEST,use_levels=False):
    h,L,P=c.pred_len,c.seq_len,PERIOD[name]
    W=min(32,max(4,L//8))
    # Fit on the trailing training portion only. Leave enough mature history.
    fit_start=max(L+h+max(W,3*P),ends[0]-max(2*h,min(2048,ends[0]//4)))
    first=fit_start-h-max(W,3*P)
    assert first>=L and fit_start<=ends[0]-h
    model=Model(c).cuda().eval()
    ckpt=(next((REPO/"checkpoints").glob(f"ETTh1_336_{h}_*/checkpoint.pth"))
          if name=="etth1" else OUT/f"{name}_{h}"/"checkpoint.pth")
    model.load_state_dict(torch.load(checkpoint or ckpt,weights_only=True))
    split=[(fit_start,ends[0]),(ends[0],ends[1]),(ends[1],ends[2])]
    # Partition independent channels to bound the rolling cache.
    chunk=max(1,min(c.enc_in,3_000_000//((ends[2]-first)*h)))
    totals=np.zeros((2,len(METHODS),2))
    device=data.device
    hist=torch.arange(-L,0,device=device)
    future=torch.arange(h,device=device)
    o=torch.arange(first,ends[2]-h+1,device=device)
    saved={m:[] for m in ("bias","recent","phase","joint")}
    for j in range(0,c.enc_in,chunk):
        s=data[:,j:j+chunk]
        pred=torch.cat([model(s[orig[:,None]+hist]) for orig in o.split(256)])
        errors=s[o[:,None]+future]-pred
        offset=torch.arange(fit_start-first,len(o),device=device)
        if use_levels:
            # Equal-capacity control: blend forecasts with raw recent/phase levels.
            origin=o[offset]
            raw=pred[offset]
            level=s.unfold(0,W,1).mean(-1)[origin-W,None]
            same=sum(s[origin[:,None]-(P-future%P)-i*P] for i in range(3))/3
            r,p=level-raw,same-raw
        else:
            r,p=history_features(errors,offset,P,W)
        fit_end=ends[0]-h+1-fit_start
        weights=fit(r[:fit_end],p[:fit_end],errors[fit_start-first:fit_start-first+fit_end])
        for m in saved:
            saved[m].append(weights[m].cpu())
        for k,(lo,end) in enumerate(split[1:]):
            i=slice(lo-first,end-h+1-first)
            f=slice(lo-fit_start,end-h+1-fit_start)
            truth_errors=errors[i]
            for mi,method in enumerate(METHODS):
                if method=="base": delta=0
                elif method=="persistence": delta=s[o[i]-1,None]-pred[i]
                elif method=="bias": delta=weights["bias"][0]
                elif method=="unit_recent": delta=r[f]
                elif method=="recent": delta=weights["recent"][0]*r[f]
                elif method=="phase": delta=weights["phase"][0]*p[f]
                else: delta=weights["joint"][0]*r[f]+weights["joint"][1]*p[f]
                residual=(truth_errors-delta).double()
                totals[k,mi]+= [residual.square().sum().item(), residual.abs().sum().item()]
    for k,(lo,end) in enumerate(split[1:]):
        totals[k]/=(end-h+1-lo)*h*c.enc_in
    assert np.allclose(totals[1,0],reference,atol=2e-5,rtol=0)
    # Fixed deployment rule: choose only by whole validation period.
    eligible=[METHODS.index(m) for m in ("recent","phase","joint")]
    best=min(eligible,key=lambda m:totals[0,m,0])
    chosen=best if totals[0,best,0] < .99*totals[0,0,0] else 0
    torch.save(dict(weights={m:torch.cat(parts,2) for m,parts in saved.items()},
                    chosen=METHODS[chosen],period=P,width=W,lookback=L,horizon=h),
               dest/f"{name}_{h}.pt")
    return [dict(dataset=name,horizon=h,method=m,chosen=METHODS[chosen],
                 val_mse=v[0],val_mae=v[1],test_mse=t[0],test_mae=t[1])
            for m,v,t in zip((*METHODS,"selected"),[*totals[0],totals[0,chosen]],
                             [*totals[1],totals[1,chosen]])]


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    baseline=pd.read_csv(ROOT/"main_table_results.csv").set_index(["dataset","horizon"])
    rows=[]
    for name in PERIOD:
        configs=list(settings(name))
        data,ends=load_series(configs[0])
        for c in configs:
            path=DEST/f"{name}_{c.pred_len}.csv"
            if path.exists():
                result=pd.read_csv(path).to_dict("records")
            else:
                t=time.perf_counter()
                result=experiment(name,c,data,ends,baseline.loc[(name,c.pred_len),["MSE","MAE"]].values)
                pd.DataFrame(result).to_csv(path.with_suffix(".tmp"),index=False)
                path.with_suffix(".tmp").replace(path)
                print(name,c.pred_len,result[-1]["chosen"],round(time.perf_counter()-t,1),flush=True)
            rows.extend(result)
    pd.DataFrame(rows).to_csv(DEST/"results.csv",index=False)

