"""Sample the original DLinear checkpoints on aligned validation forecast origins."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def read_series(shared, dataset):
    """Return float32 train+validation values, dates, split ends, and channel names."""
    contract = json.loads((shared / "data_contract.json").read_text(encoding="utf-8"))[dataset]
    train_end, val_end = contract["train_end"], contract["val_end"]
    frame = pd.read_csv(shared / "datasets" / contract["file"], nrows=val_end)
    dates = frame.pop("date").astype(str).to_numpy(dtype=str)
    values = frame.to_numpy(dtype=np.float64)
    if len(frame) != val_end or not np.isfinite(values).all() or frame.shape[1] < 1:
        raise ValueError("Unexpected values in " + dataset)
    train = values[:train_end]
    mean = train.mean(axis=0)
    var = train.var(axis=0)
    eps = np.finfo(np.float64).eps
    near_constant = var <= train_end * eps * var + (train_end * mean * eps) ** 2
    scale = np.where(near_constant, 1.0, np.sqrt(var))
    return ((values - mean) / scale).astype(np.float32), dates, train_end, val_end, frame.columns.to_numpy(dtype=str)


def checkpoint_for(baseline, dataset, horizon):
    if dataset == "etth1":
        matches = list((baseline / "LTSF-Linear" / "checkpoints").glob(
            f"ETTh1_336_{horizon}_*/checkpoint.pth"))
        if len(matches) != 1:
            raise FileNotFoundError("Expected exactly one ETTh1 checkpoint")
        return matches[0]
    return baseline / "main_table" / f"{dataset}_{horizon}" / "checkpoint.pth"


def load_model_class(baseline):
    path = baseline / "LTSF-Linear" / "models" / "DLinear.py"
    spec = importlib.util.spec_from_file_location("archived_dlinear", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def run(shared, baseline, output, maximum):
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if maximum < 1:
        raise ValueError("max-origins must be positive")
    output.mkdir(parents=True, exist_ok=True)
    contract = json.loads((shared / "data_contract.json").read_text(encoding="utf-8"))
    model_class = load_model_class(baseline)

    with torch.inference_mode():
        for dataset, case in contract.items():
            values, _, train_end, val_end, channels = read_series(shared, dataset)
            lookback = case["lookback"]
            last = val_end - max(case["horizons"])
            starts = np.linspace(train_end, last, min(maximum, last - train_end + 1), dtype=np.int64)
            if len(starts) == 0 or len(np.unique(starts)) != len(starts):
                raise ValueError("No common validation origins for " + dataset)
            inputs = torch.from_numpy(values[starts[:, None] + np.arange(-lookback, 0)])
            for horizon in case["horizons"]:
                model = model_class(SimpleNamespace(seq_len=lookback, pred_len=horizon,
                                                    enc_in=len(channels), individual=False))
                checkpoint = checkpoint_for(baseline, dataset, horizon)
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                model.eval()
                preds = np.concatenate([model(batch).numpy() for batch in inputs.split(8)])
                truth = values[starts[:, None] + np.arange(horizon)]
                if preds.shape != truth.shape or not np.isfinite(preds).all():
                    raise ValueError("Unexpected prediction values")
                final = output / f"{dataset}_{horizon}.npz"
                temporary = output / f".{dataset}_{horizon}.partial"
                if final.exists() or temporary.exists():
                    raise FileExistsError(final)
                with temporary.open("xb") as stream:
                    np.savez(stream, starts=starts, preds=preds, truth=truth,
                             channel_names=channels, train_end=train_end, val_end=val_end,
                             lookback=lookback, horizon=horizon,
                             checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                os.replace(temporary, final)
                print(dataset, horizon, preds.shape, int(starts[0]), int(starts[-1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-origins", type=int, default=48)
    args = parser.parse_args()
    run(args.shared, args.baseline, args.output, args.max_origins)
