"""Independent replay using observation-time-aligned errors and saved gains."""
import numpy as np
import pandas as pd
import torch
from run_main_table import OUT, REPO, Model, settings, load_series
from run_phase_calibration import DEST, PERIOD

def correct_current(raw, observed, issued, state):
    """raw: [H,C]. Both historical arrays end at t-1 and use chronological order."""
    h,c=raw.shape
    w,p=state["width"],state["period"]
    method=state["chosen"]
    if method=="base":
        return raw
    k=torch.arange(h,device=raw.device)
    needed=h-1+max(w,3*p)
    if len(issued)<needed or len(observed)<max(w,3*p):
        raise ValueError("Historical forecasts/observations needed for calibration")
    recent=sum(observed[-d]-issued[-d-k,k] for d in range(1,w+1))/w
    phase=sum(observed[-d]-issued[-d-k,k] for d in [p-k%p+i*p for i in range(3)])/3
    weights=state["weights"][method].to(raw.device)
    if method=="recent": return raw+weights[0]*recent
    if method=="phase": return raw+weights[0]*phase
    return raw+weights[0]*recent+weights[1]*phase

@torch.inference_mode()
def audit(name,c,series,ends,expected):
    h,L=c.pred_len,c.seq_len
    state=torch.load(DEST/f"{name}_{h}.pt",weights_only=True)
    p,w,method=state["period"],state["width"],state["chosen"]
    ckpt=(next((REPO/"checkpoints").glob(f"ETTh1_336_{h}_*/checkpoint.pth"))
          if name=="etth1" else OUT/f"{name}_{h}"/"checkpoint.pth")
    model=Model(c).cuda().eval()
    model.load_state_dict(torch.load(ckpt,weights_only=True))
    k=torch.arange(h,device=series.device)
    past=torch.arange(-L,0,device=k.device)
    start=ends[1]
    first=start-h-max(3*p,w)
    origins=torch.arange(first,ends[2]-h+1,device=k.device)
    timestamps=torch.arange(start-max(w,3*p),ends[2]-h,device=k.device)
    test=origins[origins>=start]
    n=len(test)
    relative=test-timestamps[0]
    sums=np.zeros((4,n))
    chunk=max(1,min(c.enc_in,2_000_000//(len(origins)*h)))
    for j in range(0,c.enc_in,chunk):
        s=series[:,j:j+chunk]
        pred=torch.cat([model(s[g[:,None]+past]) for g in origins.split(256)])
        # At time q this row becomes known: the h-th prediction made at q-h.
        mature=s[timestamps,None]-pred[timestamps[:,None]-k-first,k]
        recent=mature.unfold(0,w,1).mean(-1)[relative-w]
        phase=sum(mature[relative[:,None]-(p-k%p)-a*p,k] for a in range(3))/3
        raw=pred[test-first]
        corr=raw
        if method!="base":
            gains=state["weights"][method][:,:,j:j+chunk].cuda()
            corr=raw+gains[0]*(phase if method=="phase" else recent)
            if method=="joint": corr=corr+gains[1]*phase
        truth=s[test[:,None]+k]
        seas=s[test[:,None]-(p-k%p)]
        for i,v in enumerate([(raw-truth).square(),(corr-truth).square(),
                               (corr-truth).abs(),(seas-truth).square()]):
            sums[i]+=v.double().sum((1,2)).cpu().numpy()
        # First and last predictions reconstructed with no future truth supplied.
        sliced={**state,"weights":{m:v[:,:,j:j+chunk] for m,v in state["weights"].items()}}
        for a in [0,n-1]:
            t=int(test[a])
            value=correct_current(raw[a],s[:t],pred[:t-first],sliced)
            torch.testing.assert_close(value,corr[a],atol=1e-4,rtol=1e-5)
    base,sel,mae,seas=sums/(h*c.enc_in)
    assert np.allclose([sel.mean(),mae.mean()],expected,rtol=0,atol=2e-5)
    delta=sel-base
    # Moving-block bootstrap of origin-level paired MSE differences.
    bounds=[float("nan")]*2
    if n>=4*h:
        rng=np.random.default_rng(2021)
        prefix=np.r_[0.,delta.cumsum()]
        full,rem=divmod(n,h)
        blocks=rng.integers(0,n-h+1,size=(1000,full))
        totals=(prefix[blocks+h]-prefix[blocks]).sum(1)
        if rem:
            b=rng.integers(0,n-rem+1,size=1000)
            totals+=prefix[b+rem]-prefix[b]
        bounds=np.quantile(totals/n,[.025,.975])
    return dict(dataset=name,horizon=h,origins=n,chosen=method,base_mse=base.mean(),
                selected_mse=sel.mean(),selected_mae=mae.mean(),seasonal_naive_mse=seas.mean(),
                delta=delta.mean(),block_low=bounds[0],block_high=bounds[1])

if __name__=="__main__":
    rows=[]
    scores=pd.read_csv(DEST/"results.csv").query("method=='selected'").set_index(["dataset","horizon"])
    for name in PERIOD:
        configs=list(settings(name))
        series,ends=load_series(configs[0])
        for c in configs:
            entry=scores.loc[(name,c.pred_len)]
            rows.append(audit(name,c,series,ends,entry[["test_mse","test_mae"]].values.astype(float)))
            print(name,c.pred_len,"verified",flush=True)
    pd.DataFrame(rows).to_csv(DEST/"replay.csv",index=False)

