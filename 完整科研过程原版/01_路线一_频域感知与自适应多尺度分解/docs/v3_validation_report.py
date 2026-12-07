"""Collect paired validation metrics for the Route 1 Stage 3 report."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev


ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent / "shared_benchmark"
METRICS = ("MSE", "MAE", "first_mse", "late_mse")
ABLATION_METRICS = METRICS + ("diff_mse", "high_complex_l1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(directory):
    return {path.stem: read(path) for path in sorted(directory.glob("*.json"))}


def improvements(candidate, reference, keys, metrics=METRICS):
    delta = {}
    for key in keys:
        new, old = candidate[key], reference[key]
        for axis in ("dataset", "horizon", "lookback", "windows", "channels", "seed"):
            if axis in new and axis in old and new[axis] != old[axis]:
                raise ValueError(f"{key}: {axis} differs ({new[axis]} vs {old[axis]})")
        delta[key] = {metric: 100 * (1 - new[metric] / old[metric])
                      for metric in metrics if old.get(metric) and new.get(metric) is not None}
    return delta


def paired_summary(candidate, reference, keys):
    delta = improvements(candidate, reference, keys)
    summary = {"cells": len(keys)}
    for metric in METRICS:
        d = [row[metric] for row in delta.values() if metric in row]
        if d:
            metric_keys = [key for key in delta if metric in delta[key]]
            summary[metric] = {
                "candidate": mean(candidate[key][metric] for key in metric_keys),
                "reference": mean(reference[key][metric] for key in metric_keys),
                "relative_improvement_pct": mean(d),
                "wins": sum(val > 0 for val in d),
                "min": min(d),
                "max": max(d),
            }
    return summary, delta


def compare(runs, require_complete):
    design = read(SHARED / "stage3_design.json")
    contract = read(SHARED / "data_contract.json")
    expected = {f"{dataset}_{h}" for dataset, spec in contract.items() for h in spec["horizons"]}
    repeat = {key for key in expected if key.rsplit("_", 1)[0] in design["rep_datasets"]}
    cases = {case.replace(":", "_") for case in design["r1"]["cases"]}
    main = records(runs / "r1_v3/seed2021/full/validation")
    baseline = records(SHARED / "stage2_v0/full/validation")
    comparisons, replicates, ablations, missing = {}, {}, {}, {}
    only_expected = sorted(main.keys() & expected & baseline.keys())
    missing["full"] = sorted(expected - (main.keys() & baseline.keys()))
    versions = {
        "v0_DLinear": baseline,
        "v1_spectral": records(ROUTE / "results/stage2/v1_spectral/full/validation"),
        "v2_bridge": records(ROUTE / "results/stage2/v2_bridge/full/validation"),
    }
    for version, reference in versions.items():
        paired_keys = sorted(set(only_expected) & reference.keys())
        summary, by_cell = paired_summary(main, reference, paired_keys)
        by_dataset = {
            dataset: paired_summary(
                main, reference, [key for key in paired_keys if key.rsplit("_", 1)[0] == dataset]
            )[0]
            for dataset in contract
        }
        comparisons[version] = dict(overall=summary, by_dataset=by_dataset, by_cell=by_cell)

    shared_seed_cells = repeat.copy()
    seed_deltas = {}
    for seed in design["seeds"]:
        forecast = main if seed == 2021 else records(runs / f"r1_v3/seed{seed}/full/validation")
        dlinear = baseline if seed == 2021 else records(runs / f"v0_mse/seed{seed}/full/validation")
        keys = sorted(repeat & forecast.keys() & dlinear.keys())
        missing[f"seed{seed}_replication"] = sorted(repeat - set(keys))
        overall, deltas = paired_summary(forecast, dlinear, keys)
        seed_deltas[str(seed)] = deltas
        replicates[str(seed)] = {
            "overall": overall,
            "by_cell": {
                key: {
                    "v3": {metric: forecast[key][metric] for metric in METRICS},
                    "dlinear": {metric: dlinear[key][metric] for metric in METRICS},
                    "relative_improvement_pct": deltas[key],
                    "checkpoint_sha256": forecast[key]["checkpoint_sha256"],
                    "dlinear_checkpoint_sha256": dlinear[key]["checkpoint_sha256"],
                }
                for key in keys
            },
        }
        shared_seed_cells.intersection_update(keys)
    if shared_seed_cells:
        stable = {}
        for metric in ("MSE", "MAE"):
            reductions = {seed: mean(results[key][metric] for key in shared_seed_cells)
                          for seed, results in seed_deltas.items()}
            stable[metric] = {
                "all_seeds_win": sum(all(results[key][metric] > 0 for results in seed_deltas.values())
                                     for key in shared_seed_cells),
                "seed_means": reductions,
                "mean_over_seed_means": mean(reductions.values()),
                "sample_sd_over_seed_means": stdev(reductions.values()),
            }
        replicates["common_cells"] = {"keys": sorted(shared_seed_cells), **stable}

    for variant in design["r1"]["variants"]:
        control = records(runs / f"r1_v3/seed2021/{variant}/validation")
        keys = sorted(cases & control.keys() & main.keys())
        missing[variant] = sorted(cases - set(keys))
        by_cell = improvements(main, control, keys, ABLATION_METRICS)
        ablations[variant] = {
            key: {"relative_improvement_pct": by_cell[key],
                  "full": compact(main[key]), "control": compact(control[key])} for key in keys
        }
    if require_complete and any(missing.values()):
        raise ValueError(f"Incomplete preregistered validation: {missing}")

    matched_latency = [main[key]["inference_ms_per_microbatch"] / baseline[key]["inference_ms_per_microbatch"]
                       for key in only_expected if main[key]["microbatch"] == baseline[key]["microbatch"]]
    costs = {
        "peak_nvml_mib": max((main[key]["physical_peak_mib"] for key in only_expected), default=None),
        "matched_microbatch_cells": len(matched_latency),
        "matched_median_latency_ratio": median(matched_latency) if matched_latency else None,
    }
    return {"missing": missing, "comparisons": comparisons, "replicates": replicates,
            "ablations": ablations, "costs": costs,
            "main_cells": {key: compact(main[key]) for key in only_expected}}


def compact(row):
    keys = ("MSE", "MAE", "first_mse", "late_mse", "last_value_mse", "diff_mse",
            "high_complex_l1", "diff_power_ratio", "spectral_high_error_fraction",
            "windows", "params", "train_seconds", "microbatch",
            "inference_ms_per_microbatch", "train_peak_mib", "physical_peak_mib",
            "seed", "variant", "checkpoint_sha256", "code_sha256",
            "model_diagnostics", "high_J_low", "high_J_high", "volatility_low", "volatility_high")
    return {key: row[key] for key in keys if key in row}


def plot_ablation(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    controls = {"k32": "K32", "energy": "Energy-only gate",
                "static": "Static gate", "single_scale": "Scale 25"}
    cases = {"electricity_96": "Electricity · 96", "ettm2_720": "ETTm2 · 720",
             "weather_96": "Weather · 96", "exchange_rate_720": "Exchange-Rate · 720",
             "ili_60": "ILI · 60"}
    panels = {"MSE": "Overall MSE", "first_mse": "First-segment MSE"}
    values = {
        panel: [[summary["ablations"][name].get(case, {}).get("relative_improvement_pct", {}).get(panel)
                 for case in cases] for name in controls]
        for panel in panels
    }
    pairs = [value for grid in values.values() for row in grid for value in row if value is not None]
    if not pairs:
        raise ValueError("Figure needs at least one paired validation ablation.")
    limit = max(5, 5 * ((max(abs(value) for value in pairs) // 5) + 1))
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    cmap = matplotlib.colormaps["PiYG"].with_extremes(bad="#ededed")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.2, 3.5), layout="constrained")
    for ax, (metric, title) in zip(axes, panels.items()):
        grid = values[metric]
        image = ax.imshow([[float("nan") if val is None else val for val in row] for row in grid],
                          aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks(range(len(cases)), cases.values(), rotation=31, ha="right")
        ax.set_yticks(range(len(controls)), controls.values())
        ax.set_title(title, fontweight="bold")
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                label = "—"
                color = "black"
                if value is not None:
                    rounded = round(value, 2)
                    label = f"{rounded:+.2f}" if rounded else "0.00"
                    channels = cmap(norm(value))[:3]
                    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                              for c in channels]
                    luminance = sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722)))
                    if luminance < 0.179:
                        color = "white"
                ax.text(x, y, label, ha="center", va="center", color=color)
        ax.tick_params(length=0)
    fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02,
                 label="Full-model MSE reduction vs control (%)")
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=SHARED / "stage3_runs")
    parser.add_argument("--summary", type=Path, default=ROUTE / "results/v3_validation_summary.json")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = compare(args.runs, args.require_complete)
    args.summary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.figure:
        plot_ablation(result, args.figure)
