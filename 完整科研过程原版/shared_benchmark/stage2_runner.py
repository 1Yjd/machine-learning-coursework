"""Stage 2 chronological training, validation, and locked test evaluation."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from probe_cuda import check_binding, require_capacity, verify_process_memory
from validation_v0 import checkpoint_for, load_model_class

SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parent
ARCHIVE = ROOT / "00_前期小改进_冻结模型滚动误差校正" / "DLinear-ETTh1"
EPOCHS = 10
PATIENCE = 3
SEED = 2021


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(version):
    if version is None:
        return file_sha(ARCHIVE / "LTSF-Linear/models/DLinear.py")
    dirs = [version]
    if version.name.startswith("v2_"):
        dirs += sorted(version.parent.glob("v1_*"))
    digest = hashlib.sha256()
    for directory in dirs:
        for path in sorted(directory.glob("*")):
            if path.suffix in (".py", ".json") and path.is_file():
                digest.update(str(path.relative_to(version.parent)).encode())
                digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("stage2_graph_training.py").read_bytes())
    return digest.hexdigest()


def opts(dataset, horizon):
    src = ARCHIVE / "LTSF-Linear/scripts/EXP-LongForecasting/Linear" / f"{dataset}.sh"
    for match in src.read_text().split("python -u run_longExp.py")[1:]:
        args = dict(re.findall(r"--(\w+)\s+([^\s\\>]+)", match.split(">logs")[0]))
        if int(args["pred_len"]) == horizon:
            return int(args["batch_size"]), float(args.get("learning_rate", "0.0001"))
    raise ValueError((dataset, horizon))


def series(case, phase):
    end = case["test_end"] if phase == "test" else case["val_end"]
    frame = pd.read_csv(SHARED / "datasets" / case["file"], nrows=end)
    frame.pop("date")
    raw = frame.to_numpy(dtype=np.float64)
    if len(raw) != end or not np.isfinite(raw).all():
        raise ValueError(case)
    values = StandardScaler().fit(raw[:case["train_end"]]).transform(raw)
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def load_model(version, lookback, horizon, channels, variant):
    if version is None:
        return load_model_class(ARCHIVE)(SimpleNamespace(seq_len=lookback, pred_len=horizon,
                                                        enc_in=channels, individual=False))
    spec = importlib.util.spec_from_file_location("stage2_" + version.name, version / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model(lookback, horizon, channels, variant=variant)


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


def historical(dataset, horizon):
    if dataset != "etth1":
        p = ARCHIVE / "main_table" / f"{dataset}_{horizon}" / "result.json"
        meta = read_json(p)
        return meta["seconds"], meta["best_epoch"], meta["peak_mib"]
    suffix = "" if horizon == 96 else f"_{horizon}"
    text = (ARCHIVE / f"baseline{suffix}.log").read_text(encoding="utf-8-sig")
    wall = re.search(r"Elapsed seconds:\s*([0-9.]+)", text)
    peak = re.search(r"Peak allocated MiB:\s*([0-9.]+)", text, re.I)
    vals = re.findall(r"Epoch: (\d+), Steps: \d+.+?Vali Loss:\s*([0-9.]+)", text)
    return (float(wall.group(1)) if wall else None,
            int(min(vals, key=lambda x: float(x[1]))[0]) if vals else None,
            float(peak.group(1)) if peak else None)


def origin_features(x):
    recent = x[:, -13:].diff(dim=1).square().mean(dim=(1, 2))
    earlier = x[:, :-12].diff(dim=1).square().mean(dim=(1, 2))
    return ((recent + 1e-8) / (earlier + 1e-8)).log(), (recent + 1e-8).sqrt()


def thresholds(values, case, microbatch, past):
    last = case["train_end"] - 1
    starts = torch.arange(case["lookback"], last + 1, device="cuda")
    pieces = [origin_features(values[b[:, None] + past]) for b in starts.split(microbatch)]
    return [torch.quantile(torch.cat([piece[i] for piece in pieces]), torch.tensor([.25, .75], device="cuda"))
            for i in range(2)]


def full_metrics(model, iterator, cuda, past, future, microbatch, diagnostic, spectral, boundaries):
    channels = cuda.shape[1]
    horizon = future.numel()
    first = 6 if past.numel() == 104 else 24
    sums = torch.zeros(9, dtype=torch.float64, device="cuda")
    per_channel = torch.zeros(channels, dtype=torch.float64, device="cuda")
    strata = torch.zeros((2, 2, 5), dtype=torch.float64, device="cuda")
    diag_sums = {}
    origins = 0
    with torch.inference_mode():
        for starts in iterator:
            for x, y in batch_parts(starts, microbatch, cuda, past, future):
                pred = model(x)
                residual = pred - y
                sq = residual.square()
                batch_size = x.shape[0]
                sums[0] += sq.sum(dtype=torch.float64)
                sums[1] += residual.abs().sum(dtype=torch.float64)
                origins += batch_size
                if not diagnostic:
                    continue
                first_sq = sq[:, :first].mean(dim=(1, 2))
                late_sq = sq[:, -first:].mean(dim=(1, 2))
                mse = sq.mean(dim=(1, 2))
                bias = residual.mean(dim=(1, 2))
                last = (x[:, -1:] - y).square().mean(dim=(1, 2))
                sums[2] += first_sq.sum(dtype=torch.float64)
                sums[3] += late_sq.sum(dtype=torch.float64)
                sums[4] += pred.diff(dim=1).square().sum(dtype=torch.float64)
                sums[5] += y.diff(dim=1).square().sum(dtype=torch.float64)
                sums[6] += last.sum(dtype=torch.float64)
                per_channel += sq.sum(dim=(0, 1), dtype=torch.float64)
                if spectral:
                    spectral_sq = torch.fft.rfft(residual.transpose(1, 2).contiguous(), norm="ortho").abs().square()
                    sums[7] += spectral_sq[..., (horizon // 8 + 1):].sum(dtype=torch.float64)
                    sums[8] += spectral_sq.sum(dtype=torch.float64)
                for axis, values in enumerate(origin_features(x)):
                    data = torch.stack((torch.ones_like(mse), mse, first_sq, bias, last), dim=1).double()
                    strata[axis, 0] += (data * (values <= boundaries[axis][0])[:, None]).sum(dim=0)
                    strata[axis, 1] += (data * (values >= boundaries[axis][1])[:, None]).sum(dim=0)
                if hasattr(model, "diagnostics"):
                    for name, value in model.diagnostics(x).items():
                        if value.numel() != batch_size:
                            raise ValueError((name, value.shape))
                        diag_sums[name] = diag_sums.get(name, 0) + value.sum(dtype=torch.float64)
    items = origins * horizon * channels
    sums = sums.tolist()
    metrics = {"MSE": sums[0] / items, "MAE": sums[1] / items, "windows": origins}
    if not diagnostic:
        return metrics
    metrics.update(first_mse=sums[2] / origins, late_mse=sums[3] / origins,
                   diff_power_ratio=sums[4] / max(sums[5], 1e-18), last_value_mse=sums[6] / origins,
                   spectral_high_error_fraction=sums[7] / max(sums[8], 1e-18) if spectral else None,
                   channel_mse=(per_channel / (origins * horizon)).tolist())
    if diag_sums:
        metrics["model_diagnostics"] = {name: val.item() / origins for name, val in diag_sums.items()}
    for axis, label in enumerate(("high_J", "volatility")):
        for category, side in enumerate(("low", "high")):
            n, *v = strata[axis, category].tolist()
            metrics[f"{label}_{side}"] = {"n": int(n), **dict(
                zip(("mse", "first_mse", "bias", "last_mse"), (x / n if n else None for x in v)))}
    return metrics


def train(model, values, case, horizon, batch, lr, micro, past, future, benchmark, gpu):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_end, val_end = case["train_end"], case["val_end"]
    train_iter = loader(case["lookback"], train_end - horizon, batch, shuffle=True)
    val_iter = loader(train_end, val_end - horizon, batch, shuffle=True)
    state, best, best_epoch, history = None, float("inf"), 0, []
    physical_peak = verify_process_memory()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for starts in train_iter:
            optimizer.zero_grad(set_to_none=True)
            for x, y in batch_parts(starts, micro, values, past, future):
                loss = torch.nn.functional.mse_loss(model(x), y)
                if hasattr(model, "training_penalty"):
                    loss = loss + model.training_penalty(x)
                (loss * (len(x) / len(starts))).backward()
            optimizer.step()
        model.eval()
        total = torch.zeros((), dtype=torch.float64, device="cuda")
        with torch.inference_mode():
            for starts in val_iter:
                for x, y in batch_parts(starts, micro, values, past, future):
                    total += (model(x) - y).square().mean() * (len(x) / len(starts))
        # The historical evaluation constructed a test iterator each epoch. Advance the
        # CPU generator in the same way without loading test data or labels.
        iter(DataLoader(range(1), batch_size=1, num_workers=0))
        score = total.item() / len(val_iter)
        if not np.isfinite(score):
            raise ValueError("Nonfinite early stopping validation loss")
        history.append(score)
        if score <= best:
            best, best_epoch = score, epoch
            state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
        physical_peak = max(physical_peak, verify_process_memory())
        print("EPOCH", benchmark, epoch, f"{score:.7f}", "NVML_MiB", physical_peak, flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
        optimizer.param_groups[0]["lr"] = lr * 0.5 ** (epoch - 1)
    model.load_state_dict(state)
    return history, best_epoch, physical_peak


def evaluate_case(args, case, dataset, horizon, values_cpu, values, code_sha):
    key = f"{dataset}_{horizon}"
    phase = args.phase
    version = args.version
    out = args.output / args.variant
    val_json = out / "validation" / f"{key}.json"
    phase_json = out / ("test" if phase == "test" else "validation") / f"{key}.json"
    checkpoint = (out / "weights" / f"{key}.pt") if version else checkpoint_for(ARCHIVE, dataset, horizon)
    if phase_json.exists():
        record = read_json(phase_json)
        if record["code_sha256"] != code_sha or not checkpoint.exists() or record["checkpoint_sha256"] != file_sha(checkpoint):
            raise RuntimeError(f"Frozen code or checkpoint differs from completed run {phase_json}")
        print("SKIP", key, flush=True)
        return
    current = require_capacity(args.gpu)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    lookback = case["lookback"]
    batch, lr = opts(dataset, horizon)
    micro = min(batch, 8 if values.shape[1] >= 300 else batch)
    past = torch.arange(-lookback, 0, device="cuda")
    future = torch.arange(horizon, device="cuda")
    wall_start = time.perf_counter()
    model = load_model(version, lookback, horizon, values.shape[1], args.variant)
    hist = []
    if phase != "test" and version and hasattr(model, "calibrate"):
        model.calibrate(values_cpu[:case["train_end"]], batch)
    model = model.cuda()
    train_seconds = None
    if phase == "test":
        val_record = read_json(val_json)
        if val_record["code_sha256"] != code_sha or val_record["checkpoint_sha256"] != file_sha(checkpoint):
            raise RuntimeError(f"Frozen version/checkpoint mismatch {key}")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        train_seconds = val_record["train_seconds"]
        best_epoch = val_record["best_epoch"]
        training_peak = val_record["train_peak_mib"]
        past_physical = val_record["physical_peak_mib"]
    elif version:
        x = values[torch.arange(lookback, lookback + micro, device="cuda")[:, None] + past]
        model.eval()
        ms = latency(model, x)
        del x
        from stage2_graph_training import train_graph
        use_eager = os.environ.get("STAGE2_FORCE_EAGER") == "1"
        run_train = train if use_eager else train_graph
        hist, best_epoch, past_physical = run_train(model, values, case, horizon, batch, lr, micro, past, future, key, args.gpu)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - wall_start
        training_peak = torch.cuda.max_memory_allocated() / 2**20
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(checkpoint)
    else:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        train_seconds, best_epoch, training_peak = historical(dataset, horizon)
        past_physical = 0
    model.eval()
    eval_lo = case["val_end"] if phase == "test" else case["train_end"]
    eval_end = case["test_end"] if phase == "test" else case["val_end"]
    measure_x = values[torch.arange(eval_lo, eval_lo + min(micro, eval_end - horizon - eval_lo + 1),
                                    device="cuda")[:, None] + past]
    latency_ms = latency(model, measure_x)
    del measure_x
    boundaries = None if phase == "test" else thresholds(values, case, micro, past)
    observer = full_metrics(model, loader(eval_lo, eval_end - horizon, batch), values, past, future,
                            micro, phase != "test", args.spectral, boundaries)
    physical_peak = max(past_physical, verify_process_memory())
    evidence = dict(dataset=dataset, lookback=lookback, horizon=horizon, seed=SEED, gpu=args.gpu,
                    channels=values.shape[1], batch=batch, microbatch=micro, learning_rate=lr,
                    params=sum(p.numel() for p in model.parameters() if p.requires_grad), version=version.name if version else "v0_DLinear",
                    variant=args.variant, code_sha256=code_sha, checkpoint_sha256=file_sha(checkpoint), best_epoch=best_epoch,
                    train_seconds=train_seconds, train_peak_mib=training_peak, physical_peak_mib=physical_peak,
                    eval_peak_mib=torch.cuda.max_memory_allocated() / 2**20, inference_ms_per_microbatch=latency_ms,
                    gpu_free_at_start_mib=current["free_mib"], **observer)
    if phase != "test":
        evidence["training_engine"] = ("archived" if version is None else
                                       ("eager" if use_eager else "cuda_graph"))
        evidence["monitoring_mse"] = hist
    write_json(phase_json, evidence)
    print("DONE", phase, evidence["version"], key, observer["MSE"], observer["MAE"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "test"))
    parser.add_argument("--version", type=Path)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--spectral", action="store_true")
    args = parser.parse_args()
    if args.version is not None:
        args.version = args.version.resolve(strict=True)
    if args.phase == "test":
        lock = args.output / "test_release.json"
        if not lock.is_file() or read_json(lock).get("code_sha256") != identity(args.version):
            raise RuntimeError("Test requires an out-of-band version release lock")
    require_capacity(args.gpu)
    check_binding(args.gpu, torch)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    contract = read_json(SHARED / "data_contract.json")
    code_sha = identity(args.version)
    for dataset in args.datasets or contract.keys():
        case = contract[dataset]
        values_cpu = series(case, args.phase)
        values = values_cpu.cuda()
        for horizon in case["horizons"]:
            if args.horizons is None or horizon in args.horizons:
                locks = args.output / args.variant / ".locks"
                locks.mkdir(parents=True, exist_ok=True)
                with (locks / f"{args.phase}_{dataset}_{horizon}.lock").open("a") as case_lock:
                    fcntl.flock(case_lock, fcntl.LOCK_EX)
                    evaluate_case(args, case, dataset, horizon, values_cpu, values, code_sha)
        del values
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
