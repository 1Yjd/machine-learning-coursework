"""Train-only cross-channel probes on archived DLinear checkpoints (CPU)."""
import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import oaconvolve
import torch

FILES = {key.lower(): key + ".csv" for key in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")}
FILES.update(traffic="traffic.csv", electricity="electricity.csv", weather="weather.csv",
             exchange_rate="exchange_rate.csv", ili="national_illness.csv")
SEED = 20261204
RIDGE = 0.01


def load_series(root, ds):
    path = root / "LTSF-Linear/dataset" / FILES[ds]
    if ds.startswith("ett"):
        multiple = 4 if ds.startswith("ettm") else 1
        train, valid = 8640 * multiple, 11520 * multiple
    else:
        # Count physical data lines for the original 70/10/20 boundaries.
        with path.open("rb") as f:
            n = sum(1 for _ in f) - 1
        train, valid = int(n * .7), n - int(n * .2)
    cols = pd.read_csv(path, nrows=0).drop(columns="date").columns.to_numpy()
    rng = np.random.default_rng(SEED)
    indices = np.sort(rng.choice(len(cols), min(64, len(cols)), replace=False))
    names = cols[indices].tolist()
    raw = pd.read_csv(path, nrows=valid, usecols=names)[names].to_numpy(dtype=np.float64)
    assert len(raw) == valid and np.isfinite(raw).all()
    scale = raw[:train].std(0)
    series = (raw - raw[:train].mean(0)) / np.where(scale > 0, scale, 1)
    return series.astype(np.float32), train, valid, names, len(cols)


def frozen_errors(root, model_class, ds, series, length, horizon, offsets, train):
    if ds == "etth1":
        ckpt, = (root / "LTSF-Linear/checkpoints").glob(f"ETTh1_{length}_{horizon}_*/checkpoint.pth")
    else:
        ckpt = root / f"main_table/{ds}_{horizon}/checkpoint.pth"
    model = model_class(SimpleNamespace(seq_len=length, pred_len=horizon,
                                        enc_in=series.shape[1], individual=False)).eval()
    opts = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(ckpt, map_location="cpu", **opts)
    model.load_state_dict(state)
    # Get the exact weight of the published forward on each input coordinate.
    with torch.no_grad():
        bias = model(torch.zeros(1, length, 1))[0, offsets - 1, 0].double().numpy()
        basis = model(torch.eye(length)[:, :, None])[:, offsets - 1, 0].double().numpy() - bias
        reference = model(torch.from_numpy(series[train-length:train])[None])[0, offsets-1].numpy()
    outputs = {}
    max_error = 0.
    for j, q in enumerate(offsets):
        predictions = oaconvolve(series.astype(np.float64), basis[::-1, j, None], axes=0, mode="valid") + bias[j]
        err = np.abs(predictions[train-length] - reference[j]).max()
        max_error = max(max_error, float(err))
        np.testing.assert_allclose(predictions[train-length], reference[j], atol=1e-4, rtol=1e-4)
        start = length + q - 1
        realized = np.full(series.shape, np.nan)
        realized[start:] = series[start:] - predictions[:len(series)-start]
        outputs[int(q)] = realized
    return outputs, str(ckpt.relative_to(root)), hashlib.sha256(ckpt.read_bytes()).hexdigest(), max_error


def sample_origins(lo, hi, cap, seed):
    # One random origin from each contiguous stratum; avoids clock-phase aliasing.
    n = hi - lo + 1
    assert n > 0
    bins = np.linspace(lo, hi+1, min(cap, n)+1, dtype=int)
    return np.random.default_rng(seed).integers(bins[:-1], bins[1:])


def standardize(a):
    z = a - a.mean(axis=0)
    return z / np.maximum(z.std(axis=0), 1e-10)


def train_ridge(x, y, xv):
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-10)
    z, zv = (x-mu)/sd, (xv-mu)/sd
    beta = np.linalg.solve(z.T @ z / len(z) + RIDGE * np.eye(z.shape[1]),
                           z.T @ (y-y.mean()) / len(z))
    return y - y.mean() - z @ beta, y.mean() + zv @ beta


def describe_sync(yt, yv):
    z, zv = standardize(yt), standardize(yv)
    corr, corr_v = z.T @ z / len(z), zv.T @ zv / len(zv)
    off = np.triu_indices(corr.shape[0], 1)
    r = min(4, corr.shape[0])
    eig, vec = np.linalg.eigh(corr)
    projection = vec[:, -r:]
    return dict(sync_train=float(abs(corr[off]).mean()), sync_val=float(abs(corr_v[off]).mean()),
                rank4_train=eig[-r:].sum()/np.trace(corr),
                rank4_val=np.trace(projection.T @ corr_v @ projection)/np.trace(corr_v),
                rank4_null=r/corr.shape[0])


def fit_probes(source, realized, tr, va, q, lags, delays, names):
    yt, yv = realized[tr + q - 1], realized[va + q - 1]
    c = len(names)
    ids = np.arange(c)
    blocks = {}
    for label, shift in [("peer", np.zeros(c, dtype=int)), ("stale", delays)]:
        def matrix(t):
            return np.stack([source[t[:, None] - 1 - lag - shift, ids] for lag in lags], axis=1)
        xt, xv = matrix(tr), matrix(va)
        assert np.isfinite(xt).all() and np.isfinite(xv).all()
        blocks[label] = xt, xv, standardize(xt)
    own_t, own_v = blocks["peer"][:2]
    records = []
    for j in range(c):
        y, v = yt[:, j], yv[:, j]
        rem, pred = train_ridge(own_t[:, :, j], y, own_v[:, :, j])
        row = dict(channel=names[j], base_mse=np.mean(v*v), own_mse=np.mean((v-pred)**2))
        for label in ("peer", "stale"):
            xt, xv, z = blocks[label]
            # Screen on the target's remaining TRAIN error after own-history regression.
            scores = np.abs(np.einsum("nlc,n->lc", z, rem) / len(rem))
            scores[:, j] = -np.inf
            k, p = np.unravel_index(np.argmax(scores), scores.shape)
            choices = [(label, k, p)]
            if label == "peer":
                choices.append(("latest", 0, np.argmax(scores[0])))
            for tag, k, p in choices:
                x_fit = np.column_stack((own_t[:, :, j], xt[:, k, p]))
                x_val = np.column_stack((own_v[:, :, j], xv[:, k, p]))
                tr_res, estimate = train_ridge(x_fit, y, x_val)
                row.update({tag+"_mse": np.mean((v-estimate)**2),
                            tag+"_train_mse": np.mean(tr_res**2),
                            tag+"_source": names[p], tag+"_lag": int(lags[k] + (delays[p] if label == "stale" else 0))})
            row["own_train_mse"] = np.mean(rem**2)
        records.append(row)
    return records


def run(root, out, datasets):
    sys.path.insert(0, str(root/"LTSF-Linear"))
    from models.DLinear import Model
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    detail, summaries, meta = [], [], []
    for ds in datasets:
        series, train, valid, names, total_c = load_series(root, ds)
        increments = np.diff(series.astype(np.float64), axis=0, prepend=series[:1])
        length = 104 if ds == "ili" else 336
        lags = [0, 1, 2, 4] if ds == "ili" else [0, 1, 6, 24]
        for h in ([24,36,48,60] if ds == "ili" else [96,192,336,720]):
            qs = np.array([1, h//2, h])
            errors, ckpt, sha, discrepancy = frozen_errors(root, Model, ds, series, length, h, qs, train)
            rng = np.random.default_rng(SEED + h)
            delays = rng.integers(2*h, 4*h+1, size=len(names))
            tr = sample_origins(length + h + max(lags) + max(delays), train-h, 2048, SEED+h)
            va = sample_origins(train, valid-h, 1024, SEED+h+1)
            base = dict(dataset=ds, H=h, C=total_c, C_sample=len(names), n_train=len(tr), n_val=len(va))
            meta.append(dict(**base, L=length, train_end=train, val_end=valid, checkpoint=ckpt,
                             sha256=sha, forward_abs_max=discrepancy, channels=names,
                             train_origin_first=int(tr[0]), val_origin_first=int(va[0]), val_origin_last=int(va[-1])))
            for q in qs.tolist():
                residual = errors[q]
                sync = describe_sync(residual[tr+q-1], residual[va+q-1])
                for label, src in (("realized_error", residual), ("first_difference",increments)):
                    records = fit_probes(src, residual, tr, va, q, lags, delays, names)
                    frame = pd.DataFrame(records)
                    header = dict(**base, q=q, feature=label)
                    detail.extend([dict(**header, **row) for row in records])
                    sums = frame.filter(regex=r"_mse$").sum()
                    gains = {tag+"_gain_pct": 100*(1-sums[tag+"_mse"]/sums["own_mse"])
                             for tag in ("peer","stale","latest")}
                    summaries.append(dict(**header, **sync, **gains,
                        peer_train_gain_pct=100*(1-sums["peer_train_mse"]/sums["own_train_mse"]),
                        own_gain_vs_base_pct=100*(1-sums["own_mse"]/sums["base_mse"]),
                        worsened_fraction=(frame.peer_mse > frame.own_mse).mean(),
                        nonzero_lag_fraction=(frame.peer_lag > 0).mean()))
            print(ds, h, "complete", flush=True)
    pd.DataFrame(detail).to_csv(out/"channel_level.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"lead_summary.csv",index=False)
    (out/"diagnostic_manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=FILES.keys(), default=list(FILES))
    args = parser.parse_args()
    run(args.archive.resolve(), args.out, args.datasets)

