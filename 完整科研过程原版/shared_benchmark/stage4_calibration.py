"""Validation-only sufficient statistics and predetermined calibration rules."""
import math

import numpy as np
import torch

import stage2_runner as base

MIN_REL_GAIN = 1e-4
R1_RIDGE = 0.05


def blocks(case, horizon):
    first, end = case["train_end"], case["val_end"]
    middle = (first + end) // 2
    items = [("early", first, middle - horizon),
             ("gap", max(first, middle - horizon + 1), min(middle - 1, end - horizon)),
             ("late", middle, end - horizon)]
    return [(key, lo, hi) for key, lo, hi in items if hi >= lo]


def r1_fit(summary):
    """Fit on the earlier validation targets and certify on later disjoint targets."""
    early = summary.get("early")
    late = summary.get("late")
    if not early or not late:
        return [0., 0.], {"status":"unsupported_purged_split"}
    v = early["stats"]
    gram = np.array([[v["tt"], v["ts"]], [v["ts"], v["ss"]]])
    cross = np.array([v["et"], v["es"]])
    ridge = R1_RIDGE * max(float(np.max(np.diag(gram))), 1e-12)
    penalized = gram + np.eye(2) * ridge
    candidates = [np.zeros(2)]
    for i in range(2):
        w = np.zeros(2)
        w[i] = np.clip(-cross[i] / penalized[i, i], 0, 1)
        candidates.append(w)
    line = np.array([1., -1.])
    origin = np.array([0., 1.])
    u = np.clip(-(line @ (penalized @ origin + cross)) / (line @ penalized @ line), 0, 1)
    candidates.append(origin + u * line)
    w = np.linalg.solve(penalized, -cross)
    if np.min(w) >= 0 and np.sum(w) <= 1:
        candidates.append(w)
    w = min(candidates, key=lambda z: 2 * cross @ z + z @ penalized @ z)
    def gain(values):
        t, s = w
        delta = 2 * (t * values["et"] + s * values["es"]) + (
            t*t*values["tt"] + 2*t*s*values["ts"] + s*s*values["ss"])
        return float(-delta / max(values["ee"], 1e-18))
    gains = [gain(x["stats"]) for x in (early, late)]
    accepted = min(gains) >= MIN_REL_GAIN
    return (w.tolist() if accepted else [0., 0.]), {
        "status":"accepted" if accepted else "chronology_gate_fallback",
        "ridge":ridge,"proposed":w.tolist(),"relative_mse_gains":gains}


def r3_choose(mse, structured):
    """Apply a prespecified point and structure guard to two frozen checkpoints."""
    a, b = mse["summary"], structured["summary"]
    point = b["full"]["stats"]["ee"] <= a["full"]["stats"]["ee"]
    edges = {}
    for name in ("early", "late"):
        if name in a and name in b:
            edges[name] = b[name]["stats"]["ee"] <= 1.005 * a[name]["stats"]["ee"]
    shapes = {k:b["full"]["stats"][k] / max(a["full"]["stats"][k], 1e-18)
              for k in ("diff_mse","complex_l1")}
    ok = point and all(edges.values()) and min(shapes.values()) < 1 and max(shapes.values()) <= 1.01
    return ("r3_s11" if ok else "r3_mse"), dict(point_pass=point, block_pass=edges,
            structure_ratios=shapes, missing_purged_blocks=sorted({"early","late"}-set(edges)))


def square_sum(x):
    return x.square().sum(dtype=torch.float64)


@torch.inference_mode()
def observe(method, model, anchor, values, case, L, H, batch, micro, past, future):
    names = {"r1":("ee","et","es","tt","ts","ss"),
             "r2":("ee","ed","dd"),"r3":("ee","abs","diff_mse","complex_l1")}[method]
    rows = {}
    total, total_windows = None, 0
    for name, lo, hi in blocks(case, H):
        accum = torch.zeros(len(names),dtype=torch.float64,device="cuda")
        n = 0
        for starts in base.loader(lo, hi, batch):
            for x, y in base.batch_parts(starts,micro,values,past,future):
                n += y.shape[0]
                if method == "r1":
                    a = anchor(x)
                    t, s = model.components(x)
                    e, t, s = a-y, t-a, s-a
                    stats = (square_sum(e), (e*t).sum(dtype=torch.float64), (e*s).sum(dtype=torch.float64),
                             square_sum(t), (t*s).sum(dtype=torch.float64), square_sum(s))
                elif method == "r2":
                    a, d = model.components(x)
                    e = a-y
                    stats = (square_sum(e), (e*d).sum(dtype=torch.float64), square_sum(d))
                else:
                    e = model(x) - y
                    inverse_n = H / (H-1)
                    amp = torch.fft.rfft(e.transpose(1,2).contiguous(),norm="ortho").abs()
                    pairs = amp[...,1:-1] if H % 2 == 0 else amp[...,1:]
                    stats = (square_sum(e), e.abs().sum(dtype=torch.float64),
                             square_sum(e.diff(dim=1))*inverse_n,
                             amp.sum(dtype=torch.float64)+pairs.sum(dtype=torch.float64))
                accum += torch.stack(stats)
        points=n*H*values.shape[1]
        rows[name] = dict(windows=n,elements=points,first_origin=lo,last_origin=hi,
                         stats=dict(zip(names,(accum/points).tolist())))
        total=accum if total is None else total+accum
        total_windows += n
    assert total_windows == case["val_end"]-case["train_end"]-H+1
    points=total_windows*H*values.shape[1]
    rows["full"]=dict(windows=total_windows,elements=points,stats=dict(zip(names,(total/points).tolist())))
    return rows
