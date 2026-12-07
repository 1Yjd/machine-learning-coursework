"""Paired seed and architecture controls on hourly ETT at 96/720 steps."""
import json

import pandas as pd
import torch
from torch import nn

from run_main_table import Model, ROOT, load_series, run, settings
from models.DLinear import moving_avg
from run_phase_calibration import experiment

class MultiScale(nn.Module):
    def __init__(self, learned):
        super().__init__()
        self.filters = nn.ModuleList(moving_avg(k,1) for k in (7,25,49))
        self.logits = nn.Parameter(torch.zeros(3),requires_grad=learned)

    def forward(self,x):
        trend=sum(w*f(x) for w,f in zip(self.logits.softmax(0),self.filters))
        return x-trend,trend

def multiscale(c,learned):
    model=Model(c)
    model.decompsition=MultiScale(learned)
    return model

if __name__=="__main__":
    out=ROOT/"phase_calibration"/"controls"
    rows=[]
    for name in ("etth1","etth2"):
        configs=list(settings(name))
        data,ends=load_series(configs[0])
        for c in (configs[0],configs[-1]):
            for seed in (2021,2022,2023):
                for kind,factory in (("base",Model),("equal",lambda c:multiscale(c,False)),
                                     ("learned",lambda c:multiscale(c,True))):
                    root=out/str(seed)/kind
                    folder=root/f"{name}_{c.pred_len}"
                    path=folder/"result.json"
                    if not path.exists():
                        run(name,c,data,ends,seed,root,factory)
                    info=json.loads(path.read_text())
                    rows.append([name,c.pred_len,seed,kind,info["mse"],info["mae"]])
                    if kind=="base":
                        calibrated=experiment(name,c,data,ends,[info["mse"],info["mae"]],
                                              folder/"checkpoint.pth",root)[-1]
                        rows.append([name,c.pred_len,seed,"selected",calibrated["test_mse"],calibrated["test_mae"]])
                pd.DataFrame(rows,columns=["dataset","horizon","seed","method","mse","mae"]).to_csv(out/"results.csv",index=False)
