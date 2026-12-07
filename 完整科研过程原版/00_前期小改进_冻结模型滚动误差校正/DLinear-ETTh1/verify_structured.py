"""Verify selected forecasts independently of the training/evaluation window builder."""
import json
import numpy as np
import pandas as pd
import torch
from run_structured_forecast import RESULT,ROOT,DEST,PERIOD,load_model,settings,load_series

@torch.inference_mode()
def evaluate_weights(series,start,c,period,model,coef,anchor):
    h,L=c.pred_len,c.seq_len
    xs=series.unfold(0,L,1)
    ys=series.unfold(0,h,1)
    total=np.zeros(2)
    count=0
    for j in range(0,c.enc_in,12):
        ch=slice(j,j+12)
        mat=coef if coef.ndim==2 else coef[ch]
        mat=mat.cuda()
        for t in range(start,len(series)-h+1,128):
            b=min(128,len(series)-h+1-t)
            # Layout is batch, channel, history.
            x=xs[t-L:t-L+b,ch]
            level=x[:,:,-8:].mean(-1,keepdim=True)
            centered=x-level
            edges=np.linspace(0,L,25,dtype=int)
            feats=[centered[:,:,left:right].mean(-1) for left,right in zip(edges[:-1],edges[1:])]
            feats.extend(centered[:,:,-i] for i in (1,2,3,4,6,8,12,16,24,32))
            feats.append(torch.ones_like(feats[0]))
            features=torch.stack(feats,-1)
            adj=(torch.einsum("bcd,cdh->bch",features,mat) if mat.ndim==3 else features@mat)
            if anchor=="dlinear":
                pred=model(x.transpose(1,2)).transpose(1,2)+adj
            elif anchor=="level": pred=level+adj
            else:
                cycles=min(3,L//period)
                phases=x[:,:,-cycles*period:].reshape(b,x.shape[1],cycles,period).mean(2)
                idx=torch.arange(h,device=x.device)%period
                pred=level+phases[:,:,idx]-phases.mean(-1,keepdim=True)+adj
            err=(pred-ys[t:t+b,ch]).double()
            total+=[err.square().sum().item(),err.abs().sum().item()]
            count+=err.numel()
    assert count==(len(series)-start-h+1)*h*c.enc_in
    return total/count

if __name__=="__main__":
    choices=json.loads((RESULT/"locked_choices.json").read_text())
    baseline=pd.read_csv(ROOT/"main_table_results.csv").set_index(["dataset","horizon"])
    previous=pd.read_csv(DEST/"replay.csv").set_index(["dataset","horizon"])
    measured=pd.read_csv(RESULT/"test.csv").query("method==chosen").set_index(["dataset","horizon"])
    for name,period in PERIOD.items():
        configs=list(settings(name))
        series,ends=load_series(configs[0])
        for c in configs:
            h=c.pred_len
            key=f"{name}_{h}"
            which=choices[key]["method"]
            if which=="previous":
                check=previous.loc[(name,h),["selected_mse","selected_mae"]].to_numpy(float)
            elif which=="base":
                check=baseline.loc[(name,h),["MSE","MAE"]].to_numpy(float)
            else:
                anchor,kind=which.split("_")
                p=("dlinear","level","season").index(anchor)
                mat=torch.load(RESULT/f"{key}.pt",weights_only=True,map_location="cpu")[kind][...,p*h:(p+1)*h]
                check=evaluate_weights(series,ends[1],c,period,load_model(name,c),mat,anchor)
            expected=measured.loc[(name,h),["mse","mae"]].to_numpy(float)
            np.testing.assert_allclose(check,expected,atol=3e-5,rtol=0)
            print(key,"verified",flush=True)
