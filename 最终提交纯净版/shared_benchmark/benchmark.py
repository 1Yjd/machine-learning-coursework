"""Shared forecasting data contract and setup."""

import csv
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from dlinear import Model as DLinear

SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parent
ARCHIVE = ROOT / '00_前期小改进_冻结模型滚动误差校正' / "DLinear-ETTh1"
DATA = ARCHIVE / "LTSF-Linear" / "dataset"
EPOCHS = 10
PATIENCE = 3


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def opts(dataset, horizon):
    src = ARCHIVE / "LTSF-Linear/scripts/EXP-LongForecasting/Linear" / f"{dataset}.sh"
    for match in src.read_text().split("python -u run_longExp.py")[1:]:
        args = dict(re.findall(r"--(\w+)\s+([^\s\\>]+)", match.split(">logs")[0]))
        if int(args["pred_len"]) == horizon:
            return int(args["batch_size"]), float(args.get("learning_rate", "0.0001"))
    raise ValueError((dataset, horizon))


def series(case, phase):
    end = case["test_end"] if phase == "test" else case["val_end"]
    frame = pd.read_csv(DATA / case["file"], nrows=end)
    frame.pop("date")
    raw = frame.to_numpy(dtype=np.float64)
    if len(raw) != end or not np.isfinite(raw).all():
        raise ValueError(case)
    values = StandardScaler().fit(raw[:case["train_end"]]).transform(raw)
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def loader(lo, hi, batch, shuffle=False):
    if hi < lo:
        raise ValueError((lo, hi))
    return DataLoader(range(lo, hi + 1), batch_size=batch, shuffle=shuffle,
                      drop_last=shuffle and hi - lo + 1 >= batch, num_workers=0)


def batch_parts(starts, microbatch, cuda, past, future):
    for origins in starts.to("cuda").split(microbatch):
        yield cuda[origins[:, None] + past], cuda[origins[:, None] + future]


def latency(model, x):
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(12):
            model(x)
        end.record()
        end.synchronize()
    return float(start.elapsed_time(end) / 12)


def route_dir(route):
    match, = ROOT.glob(f"0{route}_*")
    return match


def load_model(route, lookback, horizon, channels):
    if route == "v0":
        return DLinear(SimpleNamespace(seq_len=lookback, pred_len=horizon,
                                       enc_in=channels, individual=False))
    package = "forecast_route_" + route
    if package not in sys.modules:
        path = route_dir(route) / "code"
        spec = importlib.util.spec_from_file_location(package, path / "__init__.py",
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    return sys.modules[package].Model(lookback, horizon, channels)
