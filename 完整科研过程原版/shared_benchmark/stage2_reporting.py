"""Export Stage 2 validation-only evidence and, after release, test comparisons."""
import argparse
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = [
    ("v1_spectral", "v2_bridge"),
    ("v1_lowrank", "v2_protected"),
    ("v1_router", "v2_heterogeneous"),
]
CORE = ("dataset", "horizon", "lookback", "channels", "windows", "seed", "batch",
        "microbatch", "learning_rate", "params", "best_epoch", "train_seconds", "train_peak_mib",
        "inference_ms_per_microbatch", "eval_peak_mib", "physical_peak_mib", "gpu",
        "gpu_free_at_start_mib", "training_engine", "checkpoint_sha256", "code_sha256")
STRATA = ("high_J_low", "high_J_high", "volatility_low", "volatility_high")


def read_rows(path):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("*.json"))]


def dictionary(rows):
    result = {(row["dataset"], row["horizon"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate configurations")
    return result


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def basic(row, phase):
    columns = {key: row.get(key) for key in CORE}
    columns.update({phase + "_MSE": row["MSE"], phase + "_MAE": row["MAE"]})
    columns["version"] = row["version"]
    if not columns["training_engine"]:
        label = row["version"]
        columns["training_engine"] = ("archived" if label == "v0_DLinear" else
                                      ("eager" if label in ("v1_spectral", "v1_lowrank") else "cuda_graph"))
    columns["variant"] = row["variant"]
    return columns


def val_detail(row):
    result = basic(row, "val")
    for metric in ("first_mse", "late_mse", "diff_power_ratio", "last_value_mse",
                   "spectral_high_error_fraction"):
        result[metric] = row.get(metric)
    for group in STRATA:
        result.update({f"{group}_{name}": value for name, value in row.get(group, {}).items()})
    result.update(row.get("model_diagnostics", {}))
    return result


def save_version(source, destination, baseline_val, baseline_test, include_test, stage0=False):
    validation = dictionary(read_rows(source / "validation"))
    write_csv(destination / "validation_summary.csv", [basic(row, "val") for row in validation.values()])
    diagnostics = []
    channels = []
    for key, row in validation.items():
        d = val_detail(row)
        baseline = baseline_val.get(key)
        if baseline is not None:
            d["val_MSE_v0"] = baseline["MSE"]
            d["val_relative_mse_gain"] = 1 - row["MSE"] / baseline["MSE"]
            d["first_mse_v0"] = baseline.get("first_mse")
        diagnostics.append(d)
        for idx, value in enumerate(row.get("channel_mse", [])):
            reference = baseline["channel_mse"][idx] if baseline else None
            channels.append({"dataset": row["dataset"], "horizon": row["horizon"], "channel_index": idx,
                             "val_channel_mse": value, "v0_val_channel_mse": reference,
                             "relative_gain": None if not reference else 1 - value / reference})
    write_csv(destination / "validation_diagnostics.csv", diagnostics)
    write_csv(destination / "validation_channels.csv", channels)
    if include_test:
        tests = dictionary(read_rows(source / "test"))
        if len(tests) != 36 or tests.keys() != validation.keys():
            raise ValueError(f"Expected the same 36 validation/test settings: {source}")
        test_rows = []
        for key, record in tests.items():
            r = basic(record, "test")
            if (r["checkpoint_sha256"] != validation[key]["checkpoint_sha256"] or
                    r["code_sha256"] != validation[key]["code_sha256"]):
                raise ValueError(f"Checkpoint changed for {key}")
            reference = baseline_test[key]
            r["test_MSE_v0"] = reference["MSE"]
            r["test_relative_mse_gain"] = 1 - r["test_MSE"] / reference["MSE"]
            test_rows.append(r)
        write_csv(destination / "test_summary.csv", test_rows)
        return diagnostics, test_rows
    return diagnostics, []


def plot(route, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [path.name for path in paths]
    datasets = ["etth1", "etth2", "ettm1", "ettm2", "electricity", "traffic",
                "weather", "exchange_rate", "ili"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    phases = [("validation_diagnostics.csv", "val_relative_mse_gain", "Validation"),
              ("test_summary.csv", "test_relative_mse_gain", "Locked test")]
    for ax, (filename, field, title) in zip(axes[0], phases):
        for i, (folder, label, color) in enumerate(zip(paths, labels, ["#667687", "#287b91", "#db8b25"])):
            with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
                records = list(csv.DictReader(f))
            means = [100 * sum(float(r[field]) for r in records if r["dataset"] == d) / 4 for d in datasets]
            ax.bar([j + .23 * (i-1) for j in range(len(datasets))], means, .22, label=label, color=color)
        ax.axhline(0, color="#222222", linewidth=.6)
        ax.set(title=title, ylabel="Equal-horizon MSE gain vs v0 (%)",
               xticks=range(len(datasets)), xticklabels=datasets)
        ax.tick_params(axis="x", rotation=35)
        ax.legend(loc="best", fontsize=8)
    for i, (folder, label, color) in enumerate(zip(paths, labels, ["#667687", "#287b91", "#db8b25"])):
        with (folder / "validation_diagnostics.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        valid = [r for r in records if int(r["high_J_low_n"]) >= 8 and int(r["high_J_high_n"]) >= 8]
        ratio = [float(r["high_J_high_first_mse"]) / max(float(r["high_J_low_first_mse"]), 1e-12)
                 for r in valid]
        axes[1,0].scatter([i]*len(ratio), ratio, alpha=.55, color=color, s=18)
        axes[1,1].scatter([i]*len(records), [float(r["diff_power_ratio"]) for r in records],
                          alpha=.55, color=color, s=18)
    for ax, title, ylabel in zip(axes[1], ("Boundary activity", "Forecast roughness"),
                                  ("High/low first-segment validation MSE", "Forecast / truth first-difference power")):
        ax.axhline(1, color="#555555", linestyle="--", linewidth=.65)
        ax.set(title=title, ylabel=ylabel, xticks=range(3), xticklabels=["v0", "v1", "v2"])
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("DLinear Stage 2 · paired configurations and validation diagnostics")
    fig.savefig(route / "figures" / "02_stage2_evolution.png", dpi=160)
    plt.close(fig)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mechanism_plot(route, paths, route_index):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statistics import mean
    datasets = ("etth1", "etth2", "ettm1", "ettm2", "electricity", "traffic",
                "weather", "exchange_rate", "ili")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    colors = ("#6b7882", "#217787", "#d8862b")
    point_style = ("o", "s", "^")
    rows = [table(path / "validation_diagnostics.csv") for path in paths]
    if route_index == 1:
        for i, entries in enumerate(rows):
            xs, ys, hf = [], [], []
            for j, dataset in enumerate(datasets):
                bucket = [r for r in entries if r["dataset"] == dataset and int(r["high_J_high_n"]) >= 8]
                if bucket:
                    xs.append(j + (i - 1)*.12)
                    ys.append(mean(float(r["high_J_high_first_mse"]) for r in bucket))
                    hf.append(mean(float(r["spectral_high_error_fraction"]) for r in bucket))
            axes[0].scatter(xs, ys, color=colors[i], marker=point_style[i], label=f"v{i}")
            axes[1].scatter(xs, hf, color=colors[i], marker=point_style[i], label=f"v{i}")
        axes[0].set(title="Boundary activity, upper training-defined tail", ylabel="Validation first-segment MSE")
        axes[0].set_yscale("log")
        axes[1].set(title="Residual spectrum", ylabel="High-bin fraction of one-sided residual power")
    elif route_index == 2:
        for i in (1, 2):
            channels = table(paths[i] / "validation_channels.csv")
            share = []
            for dataset in datasets:
                ds = [float(row["relative_gain"]) for row in channels
                      if row["dataset"] == dataset and row["relative_gain"]]
                share.append(100 * mean(gain < -1e-6 for gain in ds))
            axes[0].scatter([j + (i-1.5)*.22 for j in range(len(datasets))], share, color=colors[i],
                            marker=point_style[i], label=f"v{i}")
        for i, key in enumerate(("gate_weak", "gate_other")):
            means = [mean(float(r[key]) for r in rows[2] if r["dataset"] == name) for name in datasets]
            axes[1].scatter([j + (i-.5)*.22 for j in range(len(datasets))], means,
                            color=colors[i+1], marker=point_style[i+1], label=("Training-defined weak", "Other")[i])
        axes[0].set(title="Cross-channel negative transfer", ylabel="Channel × horizon MSE worse than v0 (%)")
        axes[1].set(title="v2 correction gate", ylabel="Average gate weight")
        axes[1].set_ylim(0, 1)
    else:
        for i in (1, 2):
            for entry, label, ax in [("gate_entropy", "Router entropy (nats)", axes[0]),
                                     ("gate_max_mass", "Mean largest per-window expert weight", axes[1])]:
                y = [mean(float(r[entry]) for r in rows[i] if r["dataset"] == name) for name in datasets]
                ax.scatter([j + (i-1.5)*.22 for j in range(len(datasets))], y, color=colors[i],
                           marker=point_style[i], label=f"v{i}")
                ax.set_ylabel(label)
        axes[0].set(title="Distribution of router weights")
        axes[1].set(title="Concentration of router weights")
    for ax in axes:
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets, rotation=35)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Stage 2 · full-validation mechanism checks")
    fig.savefig(route / "figures" / "02_stage2_mechanisms.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    baseline = ROOT / "shared_benchmark" / "stage2_v0"
    baseline_val = dictionary(read_rows(baseline / "full" / "validation"))
    baseline_test = dictionary(read_rows(baseline / "full" / "test")) if args.include_test else {}
    for index, versions in enumerate(VERSIONS, 1):
        route, = sorted(ROOT.glob(f"0{index}_路线*"))
        dest = route / "results" / "stage2"
        save_version(baseline / "full", dest / "v0_DLinear", baseline_val, baseline_test, args.include_test, True)
        for version in versions:
            source = dest / version
            save_version(source / "full", source, baseline_val, baseline_test, args.include_test)
            for variant in sorted(source.iterdir()) if source.exists() else ():
                if variant.is_dir() and variant.name != "full":
                    save_version(variant, variant, baseline_val, {}, False)
        if args.plots:
            if not args.include_test:
                raise ValueError("Evolution plots require released test results")
            paths = [dest / "v0_DLinear", *(dest / name for name in versions)]
            plot(route, paths)
            mechanism_plot(route, paths, index)


if __name__ == "__main__":
    main()
