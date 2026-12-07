"""Run the authors' multivariate DLinear settings on one GPU."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "LTSF-Linear"
sys.path.insert(0, str(REPO))
from models.DLinear import Model
from utils.tools import adjust_learning_rate

OUT = ROOT / "main_table"
SCRIPTS = REPO / "scripts/EXP-LongForecasting/Linear"

def settings(name):
    script = (SCRIPTS / f"{name}.sh").read_text()
    length = int(re.search(r"(?m)^seq_len=(\d+)", script)[1])
    for command in script.split("python -u run_longExp.py")[1:]:
        options = dict(re.findall(r"--(\w+)\s+([^\s\\>]+)", command.split(">logs")[0]))
        yield SimpleNamespace(seq_len=length, pred_len=int(options["pred_len"]),
            enc_in=int(options["enc_in"]), individual=False, data=options["data"],
            file=options["data_path"], batch=int(options["batch_size"]),
            learning_rate=float(options.get("learning_rate", "0.0001")), lradj="type1")

def load_series(c):
    df = pd.read_csv(REPO / "dataset" / c.file)
    values = df.drop(columns="date").to_numpy(dtype=np.float64)
    assert values.shape[1] == c.enc_in and np.isfinite(values).all()
    if c.data.startswith("ETT"):
        scale = 4 if c.data.startswith("ETTm") else 1
        ends = [8640*scale, 11520*scale, 14400*scale]
    else:
        ends = [int(len(df)*0.7), len(df)-int(len(df)*0.2), len(df)]
    normalized = StandardScaler().fit(values[:ends[0]]).transform(values[:ends[-1]])
    return torch.from_numpy(np.ascontiguousarray(normalized,dtype=np.float32)).cuda(), ends

def run(name,c,series,ends,seed=2021,output=OUT,model_factory=Model):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = model_factory(c).float().cuda()
    optimizer = torch.optim.Adam(model.parameters(),lr=c.learning_rate)
    indices = []
    for i,end in enumerate(ends):
        first = 0 if i == 0 else ends[i-1] - c.seq_len
        starts = range(first, end-c.seq_len-c.pred_len+1)
        indices.append(DataLoader(starts,batch_size=c.batch,shuffle=i<2,drop_last=i<2))
    past = torch.arange(c.seq_len,device="cuda")
    future = c.seq_len + torch.arange(c.pred_len,device="cuda")
    folder = output / f"{name}_{c.pred_len}"
    folder.mkdir(parents=True,exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(1,11):
        model.train()
        for starts in indices[0]:
            starts = starts.cuda()[:,None]
            optimizer.zero_grad()
            pred = model(series[starts+past])
            loss = torch.nn.functional.mse_loss(pred,series[starts+future])
            loss.backward()
            optimizer.step()
        model.eval()
        val = torch.zeros((),device="cuda",dtype=torch.float64)
        with torch.no_grad():
            for starts in indices[1]:
                starts = starts.cuda()[:,None]
                val += torch.nn.functional.mse_loss(model(series[starts+past]),series[starts+future])
        # The official per-epoch test iterator consumes one CPU generator seed.
        # Its diagnostic loss has no effect on early stopping or model updates.
        iter(indices[2])
        score = val.item()/len(indices[1])
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation loss for {name}")
        history.append(score)
        if score <= best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(),folder/"checkpoint.pth")
        print(name,c.pred_len,epoch,round(score,6),round(time.perf_counter()-start,1),flush=True)
        if epoch-best_epoch >= 3:
            break
        adjust_learning_rate(optimizer,epoch,c)
    model.load_state_dict(torch.load(folder/"checkpoint.pth",weights_only=True))
    sse = sae = count = 0
    with torch.no_grad():
        for starts in indices[2]:
            starts = starts.cuda()[:,None]
            residual = (model(series[starts+past])-series[starts+future]).double()
            sse += residual.square().sum().item()
            sae += residual.abs().sum().item()
            count += residual.numel()
    assert count == len(indices[2].dataset)*c.pred_len*c.enc_in
    result = dict(dataset=name,horizon=c.pred_len,mse=sse/count,mae=sae/count,
        test_windows=len(indices[2].dataset),best_epoch=best_epoch,validation=history,
        seconds=round(time.perf_counter()-start,2),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2),
        config=vars(c),seed=seed)
    assert np.isfinite([result["mse"],result["mae"]]).all()
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result,indent=2))
    os.replace(tmp,folder/"result.json")
    print("DONE",name,c.pred_len,result["mse"],result["mae"],flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets",nargs="*",default=["ili","etth2","exchange_rate","ettm2","ettm1","weather","electricity","traffic"])
    args = parser.parse_args()
    for name in args.datasets:
        configs = [c for c in settings(name) if not (OUT/f"{name}_{c.pred_len}"/"result.json").exists()]
        if configs:
            series,ends = load_series(configs[0])
            for c in configs:
                run(name,c,series,ends)
            del series

