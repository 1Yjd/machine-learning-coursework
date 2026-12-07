"""Predefine lag-positive groups from original train rows only."""
import csv
import importlib.util
import json
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared_benchmark"
spec = importlib.util.spec_from_file_location("prior_probe", ROOT / "versions/v2_protected/calibration.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def score(series, length, horizon):
    n, c = series.shape
    tail = max(2*horizon, round(.30*n))
    cut, mid = n-tail, n-tail//2-tail%2
    segments = [(length, cut-horizon), (cut, mid-horizon), (mid, n-horizon)]
    origins = [prior.sample(lo, hi, cap, 2041+i+horizon)
               for i, ((lo, hi), cap) in enumerate(zip(segments, (192, 64, 64)))]
    t = torch.cat(origins)
    nfit, nf = len(origins[0]), len(origins[1])
    assert t.max() + horizon <= n
    widths, shifts = ((2, 4), (0, 1, 2, 4)) if length==104 else ((4, 16), (0, 1, 6, 24))
    own = torch.empty(len(t), c, 4, dtype=torch.float64)
    loc = [torch.empty(len(t), c, 8, dtype=torch.float64) for _ in range(2)]
    y = torch.empty(len(t), c, 3, dtype=torch.float64)
    noise = torch.empty_like(y)
    for j in range(0, c, 64):
        sl = slice(j, j+64)
        x = series[:, sl].double()
        sd, mu = torch.std_mean(x[:cut], dim=0, unbiased=False)
        x = (x-mu)/sd.clamp_min(1e-6)
        p = torch.cat((torch.zeros_like(x[:1]), x.cumsum(0)))
        q = torch.cat((torch.zeros_like(x[:1]), x.square().cumsum(0)))
        own[:, sl] = torch.stack((x[t-1], (p[t]-p[t-4])/4, x[t-24], (p[t]-p[t-24])/24), -1)
        for k, (a, b) in enumerate(prior.buckets(horizon)):
            y[:, sl, k] = (p[t+b]-p[t+a])/(b-a)
            noise[:, sl, k] = ((q[t+b]-q[t+a])/(b-a) - y[:, sl, k].square()).clamp_min(0)
        for mode in range(2):
            for i, (b, d) in enumerate((b, d) for b in widths for d in shifts):
                u = t - (d if mode else 0)
                loc[mode][:, sl, i] = (p[u]-p[u-b])/b - (p[u]-p[u-16*b])/(16*b)
    # Predictor adds identical numbers of columns in two configurations.
    # Each peer feature is a leave-target-out channel mean in standardized coordinates.
    parts = []
    for data in loc:
        feats = torch.cat((own, (data.sum(1, keepdim=True)-data)/max(1,c-1)), -1)
        pred = prior.ridge_predict(feats, y, nfit)
        sq = (pred-y[nfit:]).square() + noise[nfit:]
        parts.append(torch.stack((sq[:nf].mean(0), sq[nf:].mean(0))))
    zero, lag = parts
    score = 100*(1-lag/zero.clamp_min(1e-12))
    gains = 100*(1-lag.mean((1,2))/zero.mean((1,2)).clamp_min(1e-12))
    return (cut, mid, n, *[len(v) for v in origins]), gains, score


def write(name, rows):
    with (ROOT / "results" / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    records, cells = [], []
    for ds, c in json.loads((SHARED/"data_contract.json").read_text()).items():
        series = torch.from_numpy(pd.read_csv(SHARED/"datasets"/c["file"], nrows=c["train_end"]).drop(columns="date").to_numpy())
        for h in c["horizons"]:
            spans, gains, score_ = score(series, c["lookback"], h)
            fit_end, mid, end, nf, n1, n2 = spans
            records.append(dict(dataset=ds,H=h,fit_end=fit_end,holdout_mid=mid,train_end=end,
                                nfit=nf,n1=n1,n2=n2,holdout1_gain_pct=float(gains[0]),holdout2_gain_pct=float(gains[1]),
                                avg_gain_pct=float(gains.mean()),lag_positive=bool(gains.mean()>0)))
            for i in range(score_.shape[1]):
                for k in range(3):
                    both = score_[:,i,k]
                    cells.append(dict(dataset=ds,H=h,channel=i,bucket=k,holdout1_gain_pct=float(both[0]),
                                      holdout2_gain_pct=float(both[1]),lag_positive=bool(both.mean()>0)))
    write("stage3_training_lag_groups.csv", records)
    write("stage3_training_lag_group_cells.csv", cells)
    print(sum(r["lag_positive"] for r in records), "of", len(records), "tasks lag-positive on training")
