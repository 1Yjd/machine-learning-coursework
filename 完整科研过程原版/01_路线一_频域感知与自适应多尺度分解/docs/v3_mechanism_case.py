"""Generate the synthetic route 1 mechanism case and its standalone figure."""

import argparse
import importlib.util
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "versions" / "v3_coherence_decomp" / "model.py"
CASE_FILE = ROOT / "results" / "v3_synthetic_mechanism.json"
FIGURE_FILE = ROOT / "figures" / "03_v3_phase_mechanism.png"


def generate(model_file):
    import torch

    spec = importlib.util.spec_from_file_location("v3_coherence_decomp", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    length, horizon, period = 336, 336, 96
    time = torch.arange(length, dtype=torch.float64)
    half = length // 2
    lead = torch.arange(1, horizon + 1)
    sign = torch.where(time < half, 1, -1)
    daily = torch.sin(2 * math.pi / period * time + 0.23)
    harmonic = 0.4 * torch.sin(2 * math.pi * 16 / period * time + 0.31)
    history = torch.stack((daily + harmonic, (daily + harmonic) * sign))

    offsets = torch.arange(half, dtype=torch.float64)
    hann = torch.hann_window(half, periodic=False, dtype=torch.float64)
    frequencies = {"3 / 336": 3 / 336, "1 / 96": 1 / 96, "4 / 336": 4 / 336}
    projected = {}
    for label, frequency in frequencies.items():
        halves = torch.stack((daily, daily * sign)).unflatten(-1, (2, half))
        halves = (halves - halves.mean(dim=-1, keepdim=True)) * hann
        atoms = torch.exp(-2j * math.pi * frequency * offsets)
        left = halves[:, 0].to(torch.complex128) @ atoms
        right = halves[:, 1].to(torch.complex128) @ atoms
        right = right * torch.exp(torch.tensor(-2j * math.pi * frequency * half))
        real_cross = (left * right.conj()).real
        projected[label] = {
            "R": real_cross.tolist(),
            "C": (real_cross / left.abs() / right.abs()).tolist(),
        }

    # Calibrate both variants from the same independent, repeated synthetic cycle.
    # Probe the randomly initialized model so the programmed behavior is visible.
    calibration_time = torch.arange(1152)
    calibration = (torch.sin(2 * math.pi / period * calibration_time + 0.23)
                   + 0.4 * torch.sin(2 * math.pi * 16 / period * calibration_time + 0.31))
    x = history.float().unsqueeze(-1)
    model = module.Model(length, horizon, 1)
    model.calibrate(calibration[:, None], 32)
    cutoff = module.Model(length, horizon, 1, variant="k32")
    cutoff.calibrate(calibration[:, None], 32)
    assert model._period == cutoff._period == period

    with torch.no_grad():
        normalized, _, _ = model._normalize(x)
        residual, _, _, _ = model._decompose(normalized)
        halves = model._half_windows(residual)
        _, (coherence, energy, _) = model._physical_pattern(residual, halves)
        grid_halves = torch.fft.rfft(halves.contiguous(), n=length, dim=-1)
        grid_coherence, _, _ = model._band_statistics(
            grid_halves, model.grid_membership, model.grid_alignment
        )
        knots = model._gate(coherence, energy)[:, 0, :, 3]
        gates = torch.lerp(knots[:, :1], knots[:, 1:], model.lead_fraction)
        phase_time = torch.arange(length, length + horizon, dtype=torch.float64)
        signal_basis = torch.exp(-2j * math.pi * 16 / period * phase_time)
        full_prediction = model(x[:1])[0, :, 0].to(torch.complex128)
        cutoff_prediction = cutoff(x[:1])[0, :, 0].to(torch.complex128)
        amplitudes = {
            "full": (2 * (full_prediction @ signal_basis).abs() / horizon).item(),
            "k32": (2 * (cutoff_prediction @ signal_basis).abs() / horizon).item(),
        }
    return {
        "series_order": ["stable", "phase flipped"],
        "lookback": length,
        "horizon": horizon,
        "lead": lead.tolist(),
        "physical_period": model._period,
        "phase_boundary": half,
        "waveforms": history.tolist(),
        "history_mean_square": history.square().mean(dim=-1).tolist(),
        "fundamental_half_projection": projected,
        "high_harmonic_frequency": 16 / period,
        "high_band": [1 / 8, 1 / 4],
        "grid_high_band_coherence": grid_coherence[:, 0, 3].tolist(),
        "physical_high_band_coherence": coherence[:, 0, 3].tolist(),
        "physical_high_band_gate": gates.tolist(),
        "forecast_high_harmonic_amplitude": amplitudes,
        "trainable_weight_state": "constructor initialization",
    }


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    blue, orange, gray = "#0072B2", "#AD4300", "#657585"
    styles = (("Stable", blue, "-", "o"), ("Phase flipped", orange, "--", "s"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"}):
        fig, panels = plt.subplot_mosaic(
            [["history", "history"], ["projection", "gate"]],
            figsize=(8.6, 5.2), layout="constrained",
        )
        fig.suptitle("Phase consistency in the frequency forecast", fontsize=15,
                     fontweight="bold")

        ax = panels["history"]
        boundary = data["phase_boundary"]
        history_axis = range(data["lookback"])
        ax.axvline(boundary, color=gray, linewidth=1, linestyle=":")
        for history, (label, color, linestyle, _) in zip(data["waveforms"], styles):
            ax.plot(history_axis, history, label=label, color=color, linestyle=linestyle, linewidth=0.95)
        ax.set(title="A  ·  Equal history energy with a half-window sign change",
               xlabel="Historical step", ylabel="Synthetic value", xlim=(0, data["lookback"] - 1))
        ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=2.5)
        ax.set_ylim(-1.65, 2.18)

        ax = panels["projection"]
        ax.axhline(0, color=gray, linewidth=0.8)
        scores = data["fundamental_half_projection"]
        locations = list(range(len(scores)))
        for j, (label, color, _, marker) in enumerate(styles):
            ax.plot([pos + (j - 0.5) * 0.11 for pos in locations],
                    [pair["C"][j] for pair in scores.values()], marker=marker,
                    color=color, label=label, linestyle="none", markersize=5)
        ax.set_xticks(locations, scores.keys())
        ax.set(title="B  ·  Exact daily frequency resolves alignment",
               xlabel="Frequency (cycles per step)", ylabel="Signed coherence")
        ax.set_ylim(-1.12, 1.12)
        ax.yaxis.set_major_locator(MultipleLocator(0.5))

        ax = panels["gate"]
        for values, (label, color, linestyle, _) in zip(data["physical_high_band_gate"], styles):
            ax.plot(data["lead"], values, color=color, linestyle=linestyle,
                    linewidth=1.8, label=label)
        ax.set(title="C  ·  High-band gates at initialization",
               xlabel="Forecast lead (steps)", ylabel="Spectral gate",
               xlim=(1, data["horizon"]), ylim=(0, 1.03))
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        for ax in (panels["projection"], panels["gate"]):
            ax.grid(axis="y", linewidth=0.5, alpha=0.22)

        fig.savefig(output, dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--generate", action="store_true")
    modes.add_argument("--plot", action="store_true")
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--data", type=Path, default=CASE_FILE)
    parser.add_argument("--figure", type=Path, default=FIGURE_FILE)
    args = parser.parse_args()
    if args.generate:
        args.data.write_text(json.dumps(generate(args.model), indent=2) + "\n", encoding="utf-8")
    else:
        plot(json.loads(args.data.read_text(encoding="utf-8")), args.figure)
