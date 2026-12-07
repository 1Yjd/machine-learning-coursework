"""Forecast two predeclared Route 1 validation windows and draw their spectra."""

import argparse
import json
from pathlib import Path
import sys


ROUTE = Path(__file__).resolve().parents[1]
CASES = (("electricity", 96, 24), ("ettm2", 720, 96))
LABELS = {"truth": "Validation target", "v0": "DLinear v0", "v2": "Bridge v2",
          "k32": "v3 K32", "v3": "Coherence v3"}
SUMMARY = ROUTE / "results/v3_validation_examples.json"
FIGURE = ROUTE / "figures/03_v3_validation_forecasts.png"


def generate(root):
    import numpy as np
    import pandas as pd
    import torch

    shared = root / "shared_benchmark"
    sys.path.insert(0, str(shared))
    import stage2_runner as base

    contract = base.read_json(shared / "data_contract.json")
    runs = shared / "stage3_runs/r1_v3/seed2021"
    route, = root.glob("01_路线一*")
    stage2_v2 = route / "results/stage2/v2_bridge/full"
    selected_channel = 0
    cases = {}
    for dataset, horizon, daily_period in CASES:
        case = contract[dataset]
        first, last = case["train_end"], case["val_end"] - horizon
        origin = (first + last) // 2
        lookback = case["lookback"]
        assert first <= origin <= last
        assert origin + horizon <= case["val_end"]
        values = base.series(case, "train")
        observed = values[origin - lookback:origin].unsqueeze(0)
        truth = values[origin:origin + horizon, selected_channel].numpy().astype(np.float64)
        key = f"{dataset}_{horizon}"
        checkpoints = {
            "v0": (None, "full", base.checkpoint_for(base.ARCHIVE, dataset, horizon),
                   shared / "stage2_v0/full/validation" / f"{key}.json"),
            "v2": (route / "versions/v2_bridge", "full", stage2_v2 / "weights" / f"{key}.pt",
                   stage2_v2 / "validation" / f"{key}.json"),
            "k32": (route / "versions/v3_coherence_decomp", "k32",
                    runs / "k32/weights" / f"{key}.pt", runs / "k32/validation" / f"{key}.json"),
            "v3": (route / "versions/v3_coherence_decomp", "full",
                   runs / "full/weights" / f"{key}.pt", runs / "full/validation" / f"{key}.json"),
        }

        forecasts, hashes, model_periods = {"truth": truth}, {}, {}
        for name, (version, variant, weights, validation) in checkpoints.items():
            if not validation.exists():
                raise FileNotFoundError(f"Required fixed validation record is pending: {validation}")
            metadata = base.read_json(validation)
            hashes[name] = base.file_sha(weights)
            if metadata["checkpoint_sha256"] != hashes[name]:
                raise ValueError(f"Validation checkpoint mismatch: {key}, {name}")
            model = base.load_model(version, lookback, horizon, values.shape[1], variant)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.eval()
            if hasattr(model, "physical_period"):
                model_periods[name] = int(model.physical_period)
            with torch.inference_mode():
                forecast = model(observed)[0, :, selected_channel]
            forecasts[name] = forecast.numpy().astype(np.float64)

        data_file = shared / "datasets" / case["file"]
        field_names = [name for name in pd.read_csv(data_file, nrows=0).columns if name != "date"]
        dates = pd.read_csv(data_file, usecols=["date"], nrows=origin + horizon)["date"]
        window = np.hanning(horizon)
        nfft = 8 * horizon
        spectra = {}
        for name, result in forecasts.items():
            amplitude = 2 * np.abs(np.fft.rfft((result - result.mean()) * window, n=nfft)) / window.sum()
            amplitude[-1] /= 2
            spectra[name] = amplitude[1:].tolist()

        cases[key] = {
            "dataset": dataset, "horizon": horizon, "lookback": lookback, "seed": 2021,
            "position_basis": "zero-based row and value-column positions with date column excluded",
            "train_end_exclusive": first, "validation_end_exclusive": case["val_end"],
            "validation_origin": origin, "validation_origin_date": dates.iloc[origin],
            "validation_last_forecast_date": dates.iloc[origin + horizon - 1],
            "first_valid_origin": first, "last_valid_origin": last,
            "channel_index": selected_channel, "channel_name": field_names[selected_channel],
            "history": observed[0, :, selected_channel].tolist(),
            "daily_period": daily_period, "physical_periods_from_checkpoints": model_periods,
            "checkpoint_sha256": hashes, "dataset_contract_sha256": case["sha256"],
            "future": {name: result.tolist() for name, result in forecasts.items()},
            "mse": {name: float(np.mean((result - truth) ** 2))
                    for name, result in forecasts.items() if name != "truth"},
            "frequency_cycles_per_step": np.fft.rfftfreq(nfft)[1:].tolist(),
            "hann_one_sided_amplitude": spectra,
        }
    return {
        "selection": "Predeclared channel 0 and floor((train_end + val_end - horizon) / 2)",
        "split": "validation",
        "normalization": "Shared StandardScaler fit on the chronological training prefix",
        "spectrum": "Hann one-sided amplitude after mean removal, zero-padded to 8 × horizon and no DC",
        "plot_log_floor": 1e-5,
        "cases": cases,
    }


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    styles = {
        "v0": dict(color="#60656b", linestyle=":", linewidth=1.3),
        "v2": dict(color="#9C4B00", linestyle="--", linewidth=1.3),
        "k32": dict(color="#7C3B9A", linestyle="-.", linewidth=1.3),
        "v3": dict(color="#0072B2", linestyle="-", linewidth=1.5),
        "truth": dict(color="#15191f", linestyle="-", linewidth=1.35, alpha=0.76),
    }
    case_count = len(data["cases"])
    dataset_labels = {"electricity": "Electricity", "ettm2": "ETTm2"}
    fig, axes = plt.subplots(case_count, 2, figsize=(11.6, 3.05 * case_count),
                            squeeze=False, layout="constrained")
    for i, case in enumerate(data["cases"].values()):
        panel_name = f'{dataset_labels[case["dataset"]]} · {case["horizon"]} steps'
        trend_ax, spectrum_ax = axes[i, :]
        lead = np.arange(1, case["horizon"] + 1)
        history = case["history"][-24:]
        trend_ax.plot(np.arange(-len(history) + 1, 1), history, color="#8D969F", linewidth=1.2)
        trend_ax.axvline(0, color="#8D969F", linewidth=0.8, linestyle=":")
        for name, style in styles.items():
            trend_ax.plot(lead, case["future"][name], label=LABELS[name], **style)
            spectrum_ax.semilogy(case["frequency_cycles_per_step"],
                                 np.maximum(data["plot_log_floor"], case["hann_one_sided_amplitude"][name]),
                                 label=LABELS[name], **style)
        cutoff, daily = 32 / case["lookback"], 1 / case["daily_period"]
        spectrum_ax.axvline(daily, color="#60656b", linewidth=0.8, linestyle=":")
        spectrum_ax.axvline(cutoff, color="#7C3B9A", linewidth=0.8, linestyle=":")
        for frequency, text, color in ((daily, "daily", "#515961"), (cutoff, "K32 cutoff", "#7C3B9A")):
            spectrum_ax.annotate(text, (frequency, 0.98), xycoords=("data", "axes fraction"),
                                 xytext=(3, -1), textcoords="offset points",
                                 ha="left", va="top", color=color, fontsize=8)
        trend_ax.set(title=panel_name, ylabel="Standardized value",
                     xlabel="Lead (steps)", xlim=(-len(history) + 1, case["horizon"]))
        spectrum_ax.set(title=f"{panel_name} · future spectrum",
                        xlabel="Frequency (cycles per step)", ylabel="Hann amplitude",
                        xlim=(0, 0.5), ylim=(data["plot_log_floor"], None))
        for ax in (trend_ax, spectrum_ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="outside upper center", frameon=False)
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--generate", action="store_true")
    modes.add_argument("--plot", action="store_true")
    parser.add_argument("--root", type=Path, default=ROUTE.parent)
    parser.add_argument("--data", type=Path, default=SUMMARY)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args()
    if args.generate:
        args.data.write_text(json.dumps(generate(args.root), ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", encoding="utf-8")
    else:
        plot(json.loads(args.data.read_text(encoding="utf-8")), args.figure)
