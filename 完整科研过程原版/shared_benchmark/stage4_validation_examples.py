"""Inspect the predetermined Stage 4 validation windows without accessing test rows."""
import argparse

import torch

from stage4_runner import (SHARED, DESIGNS, STD_ARMS, TimeFreqMix, stage4_sources, build,
                           weight_path, load_state, metric_path, r3_choose)
from stage3_runner import version_dir as previous_dir, out_dir
from stage2_runner import load_model, series, read_json, write_json

EXAMPLES={
    1:(("electricity",96,0),("ettm1",192,0)),
    2:(("traffic",96,0),("exchange_rate",336,0)),
    3:(("etth2",192,-1),("exchange_rate",720,0))
}
SEED=2021


@torch.inference_mode()
def inspect(i,d,h,ch,case):
    key=f"{d}_{h}"
    values=series(case,"validation")
    L,C=case["lookback"],values.shape[1]
    ch%=C
    origin=(case["train_end"]+case["val_end"]-h)//2
    x=values[None,origin-L:origin]
    y=values[None,origin:origin+h]
    paths,digests=stage4_sources(i,SEED,key,d,h)
    # The shared builder puts only the route-one matched anchor on CUDA.
    version={j:next(SHARED.parent.glob(f"0{j}_路线*"))/"versions"/DESIGNS[j] for j in DESIGNS}
    model=load_model(version[i],L,h,C,"full").eval()
    matched=load_model(None,L,h,C,"full").eval()
    baseline=out_dir("v0_mse",SEED,"full")/"weights"/f"{key}.pt"
    matched.load_state_dict(load_state(baseline))
    v3=load_model(previous_dir(f"r{i}"),L,h,C,"full").eval()
    v3_label=("r1_v3","r2_v3","r3_s11")[i-1]
    v3.load_state_dict(load_state(out_dir(v3_label,SEED,"full")/"weights"/f"{key}.pt"))
    if i==3:
        arm,reason=r3_choose(*(read_json(metric_path(label,SEED,"validation",key))
                              for label in ("r3_mse","r3_s11")))
        model.load_state_dict(load_state(weight_path(arm,SEED,key)))
        result=model(x)
        shift=torch.linspace(-2,2,C).view(1,1,C)
        info=dict(objective=arm,
                  v3_equivariance_max_abs=float((v3(x+shift)-v3(x)-shift).abs().max()),
                  v4_equivariance_max_abs=float((model(x+shift)-result-shift).abs().max()))
        comps=model.components(x)
        info["v4_gate_mass"]=comps["gates"].mean(dim=(0,1)).tolist()
    else:
        r=read_json(metric_path(STD_ARMS[i],SEED,"validation",key))
        w=r["weights"]
        if i==1:
            model.load_spectral(load_state(paths["spectral"]),source_seed=SEED)
            model.load_state_dict(load_state(weight_path(STD_ARMS[i],SEED,key)))
            result=TimeFreqMix(model,matched,w)(x)
        else:
            model.load_archived(paths["lag"],paths["anchor"],checkpoint_sha256=digests["lag"],
                                anchor_sha256=digests["anchor"])
            model.set_gain(w)
            result=model(x)
        info={"weights":w}
    z,old=matched(x),v3(x)
    mse=[float((r-y).square().mean()) for r in (z,old,result)]
    return dict(dataset=d,horizon=h,channel=ch,origin=origin,
                observed=y[0,:,ch].tolist(),history=x[0,-min(48,L):,ch].tolist(),
                v0=z[0,:,ch].tolist(),v3=old[0,:,ch].tolist(),v4=result[0,:,ch].tolist(),
                all_channel_mse=dict(zip(("v0","v3","v4"),mse)),mechanism=info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route",type=int,choices=(1,2,3))
    a=p.parse_args()
    torch.set_num_threads(2)
    contracts=read_json(SHARED/"data_contract.json")
    for i in ([a.route] if a.route else EXAMPLES):
        obs=[inspect(i,d,h,ch,contracts[d]) for d,h,ch in EXAMPLES[i]]
        directory=next(SHARED.parent.glob(f"0{i}_路线*"))
        write_json(directory/"results/stage4_validation_examples.json",obs)
        print(i,[(r["dataset"],r["all_channel_mse"],r["mechanism"]) for r in obs],flush=True)
