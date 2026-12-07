"""Paired validation summaries and train-defined protection groups. CPU only."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent / "shared_benchmark"
V0 = SHARED / "stage2_v0" / "full"
V1 = ROUTE / "results" / "stage2" / "v1_lowrank" / "full"
V2 = ROUTE / "results" / "stage2" / "v2_protected" / "full"
GROUP_TASKS = (("etth2", 96), ("exchange_rate", 720), ("ili", 60))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(rows, filename):
    dest = ROUTE / "results" / filename
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(version):
    import torch
    torch.set_num_threads(1)
    folder = V1 if version == "v1" else V2
    items = []
    contract = read(SHARED / "data_contract.json")
    for dataset, spec in contract.items():
        for h in spec["horizons"]:
            fname = f"{dataset}_{h}.json"
            base = read(V0 / "validation" / fname)
            old = read(V1 / "validation" / fname)
            now = read(folder / "validation" / fname)
            assert now["windows"] == base["windows"] == old["windows"]
            gains = 100 * (1 - np.array(now["channel_mse"]) / np.maximum(base["channel_mse"], 1e-12))
            row = dict(dataset=dataset, H=h, windows=now["windows"], channels=now["channels"],
                       v0_mse=base["MSE"], mse=now["MSE"], v0_mae=base["MAE"], mae=now["MAE"],
                       mse_gain_v0_pct=100*(1-now["MSE"]/base["MSE"]),
                       mae_gain_v0_pct=100*(1-now["MAE"]/base["MAE"]),
                       harmed_vs_v0_pct=100*float(np.mean(gains < 0)),
                       p10_channel_gain_vs_v0_pct=float(np.quantile(gains, .1)))
            if version == "v2":
                rel = np.array(now["channel_mse"]) - old["channel_mse"]
                row.update(mse_gain_v1_pct=100*(1-now["MSE"]/old["MSE"]),
                           harmed_vs_v1_pct=100*float(np.mean(rel > 0)))
            # Phase can rotate out of the first two initialized coordinates.
            # Both the designated pair and the complete learned embedding are measured.
            state = torch.load(folder / "weights" / (fname[:-5] + ".pt"), map_location="cpu", weights_only=True)
            W = state["embed.weight"].double()
            theta = torch.arange(W.shape[1], dtype=W.dtype) * (2*math.pi/24)
            phase_response = torch.stack((theta.cos(), theta.sin())) @ W.T
            pair = torch.linalg.svdvals(phase_response[:, :2])
            full = torch.linalg.svdvals(phase_response)
            row.update(phase24_pair_sigma_min=float(pair[-1]), phase24_pair_sigma_max=float(pair[0]),
                       phase24_full_sigma_min=float(full[-1]), phase24_full_sigma_max=float(full[0]))
            row.update(now["model_diagnostics"])
            items.append(row)
    save(items, f"stage2_{version}_validation_pairs.csv")
    for j in ("mse_gain_v0_pct", "mae_gain_v0_pct", "harmed_vs_v0_pct", "p10_channel_gain_vs_v0_pct"):
        values = np.array([r[j] for r in items])
        print(j, "mean", values.mean(), "median", np.median(values), "positive", (values>0).sum())
    print("lowest", sorted(items, key=lambda r: r["mse_gain_v0_pct"])[0])
    print("highest", sorted(items, key=lambda r: r["mse_gain_v0_pct"])[-1])


def group_audit():
    import torch
    sys.path.insert(0, str(SHARED))
    import stage2_runner as run
    torch.set_num_threads(2)
    contract = read(SHARED / "data_contract.json")
    rows = []
    with torch.inference_mode():
        for ds, h in GROUP_TASKS:
            name = f"{ds}_{h}"
            case = contract[ds]
            values = run.series(case, "train")
            c = values.size(1)
            length = case["lookback"]
            models = []
            folders = (V0, V1, V2)
            for vs, folder in zip((None, "v1_lowrank", "v2_protected"), folders):
                path = None if vs is None else ROUTE / "versions" / vs
                model = run.load_model(path, length, h, c, "full")
                weights = (run.checkpoint_for(run.ARCHIVE, ds, h) if vs is None
                           else folder / "weights" / (name + ".pt"))
                record = read(folder / "validation" / (name + ".json"))
                assert run.file_sha(weights) == record["checkpoint_sha256"]
                model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                models.append(model.eval())
            stat = torch.zeros(3, c, 3, dtype=torch.float64)
            n = 0
            for t in torch.arange(case["train_end"], case["val_end"] - h + 1).split(32):
                x, y = values[t[:, None] + torch.arange(-length, 0)], values[t[:, None] + torch.arange(h)]
                for j, model in enumerate(models):
                    sq = (model(x) - y).square()
                    for k, (a, b) in enumerate(models[-1].intervals):
                        stat[j, :, k] += sq[:, a:b].sum((0, 1), dtype=torch.float64)
                n += len(x)
            widths = torch.tensor([b-a for a, b in models[-1].intervals])
            counts = widths.expand(c, -1) * n
            for k, folder in enumerate(folders):
                expected = read(folder / "validation" / (name + ".json"))["MSE"]
                assert math.isclose(float(stat[k].sum()/counts.sum()), expected, rel_tol=1e-5, abs_tol=2e-6)
            for group, mask in (("weak", models[-1].weak_mask), ("other", ~models[-1].weak_mask)):
                count = int(counts[mask].sum())
                result = (stat[:, mask].sum(1) / count).tolist()
                sd = stat[:, mask]
                rows.append(dict(dataset=ds, H=h, group=group, windows=n, channel_bucket_cells=int(mask.sum()),
                                 elements=count, v0_mse=result[0], v1_mse=result[1], v2_mse=result[2],
                                 v2_gain_vs_v1_pct=100*(1-result[2]/result[1]),
                                 v1_harmed_vs_v0_pct=float((sd[1]>sd[0]).double().mean())*100,
                                 v2_harmed_vs_v0_pct=float((sd[2]>sd[0]).double().mean())*100))
    save(rows, "stage2_validation_train_defined_groups.csv")
    for row in rows:
        print(row)


def check_calibration():
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    import torch
    torch.set_num_threads(1)
    path = ROUTE / "versions" / "v2_protected" / "calibration.py"
    spec = importlib.util.spec_from_file_location("measure_train_only", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    for ds, case in read(SHARED / "data_contract.json").items():
        raw = pd.read_csv(SHARED / "datasets" / case["file"], nrows=case["train_end"]).drop(columns="date")
        values = torch.from_numpy(np.ascontiguousarray(StandardScaler().fit_transform(raw), dtype=np.float32))
        for h in case["horizons"]:
            g, meta = module.measure(values, case["lookback"], h, values.size(1))
            score = g.mean(0) - g.std(0, unbiased=True)
            weak = score <= torch.quantile(score, .25, dim=0, keepdim=True)
            rows.append(dict(dataset=ds, H=h, channels=values.size(1),
                             fit_end=meta["fit_label_end_exclusive"], mid=meta["holdout_label_edges"][1],
                             train_end=meta["train_rows"], fit_n=meta["sampled_origin_counts"][0],
                             holdout1_n=meta["sampled_origin_counts"][1], holdout2_n=meta["sampled_origin_counts"][2],
                             median_gain1_pct=float(g[0].quantile(.5))*100,
                             median_gain2_pct=float(g[1].quantile(.5))*100,
                             median_score_pct=float(score.quantile(.5))*100,
                             score_positive_pct=float((score>0).double().mean())*100,
                             weak_cells=int(weak.sum()), total_cells=weak.numel()))
    save(rows, "stage2_training_calibration_summary.csv")
    for row in rows:
        if (row["dataset"], row["H"]) in GROUP_TASKS:
            print(row)


def check_stale_peers(version):
    """Keep the target's exact trajectory; delay every other input by 2H."""
    import torch
    sys.path.insert(0, str(SHARED))
    import stage2_runner as run
    torch.set_num_threads(2)
    contract = read(SHARED / "data_contract.json")
    folder, model_dir = ((V1, "v1_lowrank") if version == "v1" else (V2, "v2_protected"))
    rows = []
    with torch.inference_mode():
        for ds, h in GROUP_TASKS:
            case = contract[ds]
            values = run.series(case, "train")
            c, length = values.size(1), case["lookback"]
            assert case["train_end"] >= length + 2*h
            model = run.load_model(ROUTE / "versions" / model_dir, length, h, c, "full")
            fname = f"{ds}_{h}"
            weights = folder / "weights" / (fname + ".pt")
            record = read(folder / "validation" / (fname + ".json"))
            assert run.file_sha(weights) == record["checkpoint_sha256"]
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.eval()
            clean, shifted, difference, n = 0., 0., 0., 0
            for origins in torch.arange(case["train_end"], case["val_end"] - h + 1).split(32):
                idx = origins[:, None] + torch.arange(-length, 0)
                x = values[idx]
                old = values[idx - 2*h]
                y = values[origins[:, None] + torch.arange(h)]
                raw = model(x)
                clean += (raw-y).square().sum(dtype=torch.float64).item()
                for i in range(c):
                    # Vary other values and their input-derived routing scores
                    # together; static channel IDs and the target stay fixed.
                    other = old.clone()
                    other[..., i] = x[..., i]
                    altered = model(other)[..., i]
                    shifted += (altered-y[..., i]).square().sum(dtype=torch.float64).item()
                    difference += (altered-raw[..., i]).square().sum(dtype=torch.float64).item()
                n += len(origins)
            count = n*h*c
            assert math.isclose(clean/count, record["MSE"], rel_tol=1e-5, abs_tol=2e-6)
            rows.append(dict(dataset=ds, H=h, windows=n, channels=c, peer_delay=2*h,
                             natural_mse=clean/count, delayed_mse=shifted/count,
                             mse_increase_when_delayed_pct=100*(shifted/clean-1),
                             prediction_change_rms=(difference/count)**.5))
    save(rows, f"stage2_{version}_validation_delayed_peers.csv")
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("v1", "v2", "groups", "calibration", "delay_v1", "delay_v2"))
    args = parser.parse_args()
    if args.mode == "groups":
        group_audit()
    elif args.mode == "calibration":
        check_calibration()
    elif args.mode.startswith("delay_"):
        check_stale_peers(args.mode[6:])
    else:
        compare(args.mode)
