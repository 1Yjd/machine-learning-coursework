"""Training-spectrum and frozen validation-residual diagnostics, CPU only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASETS = {
    "etth1": ("ETTh1.csv", "ETTh1", 336, 24, 168),
    "etth2": ("ETTh2.csv", "ETTh2", 336, 24, 168),
    "ettm1": ("ETTm1.csv", "ETTm1", 336, 96, 672),
    "ettm2": ("ETTm2.csv", "ETTm2", 336, 96, 672),
    "electricity": ("electricity.csv", "Electricity", 336, 24, 168),
    "traffic": ("traffic.csv", "Traffic", 336, 24, 168),
    "weather": ("weather.csv", "Weather", 336, 144, 1008),
    "exchange_rate": ("exchange_rate.csv", "Exchange-Rate", 336, 0, 0),
    "ili": ("national_illness.csv", "ILI", 104, 52, 0),
}
BAND_EDGES = (0, 1/64, 1/16, 1/4, np.nextafter(.5, 1))
PALETTE = ("#127767", "#3b638f", "#95612b", "#874167")
EPS = 1e-12


def horizon_grid(key):
    return (24, 36, 48, 60) if key == "ili" else (96, 192, 336, 720)


def split_ends(path, key):
    if key.startswith("ett"):
        scale = 4 if key.startswith("ettm") else 1
        return 8640 * scale, 11520 * scale
    with path.open("rb") as source:
        rows = sum(1 for _ in source) - 1
    return int(.7 * rows), rows - int(.2 * rows)


def load_usable(path, key, include_validation):
    n_train, n_val = split_ends(path, key)
    data = pd.read_csv(path, nrows=n_val if include_validation else n_train)
    array = data.drop(columns="date").to_numpy(dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite values in {key}")
    train = array[:n_train]
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < EPS] = 1
    array -= mean
    array /= scale
    return array, n_train, n_val


def training_starts(last_start):
    return np.unique(np.rint(np.linspace(0, last_start, 48)).astype(int))


def hann_power(block):
    """One-sided power after centering and a Hann taper, DC removed."""
    length = block.shape[1]
    window = np.hanning(length)
    centered = block - block.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered * window[None, :, None], axis=1, norm="ortho")
    power = np.abs(spectrum) ** 2 / np.mean(window ** 2)
    power[:, 1:, :] *= 2
    if length % 2 == 0:
        power[:, -1, :] /= 2
    power[:, 0, :] = 0
    return power


def moving_average(block, width=25):
    pad = width // 2
    padded = np.pad(block, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    cumulative = np.pad(np.cumsum(padded, axis=1), ((0, 0), (1, 0), (0, 0)))
    return (cumulative[:, width:] - cumulative[:, :-width]) / width


def analytic_gain(period):
    if not period:
        return float("nan")
    return float(np.sin(25 * np.pi / period) / (25 * np.sin(np.pi / period)))


def boundary_score(block):
    difference = np.abs(np.diff(block, axis=1))
    # Score for each window/channel, with identical available history in all models.
    return np.log((difference[:, -12:, :].mean(axis=1) + 1e-6)
                  / (difference[:, :-12, :].mean(axis=1) + 1e-6))


def powers_by_window(data, length, with_boundary):
    starts = training_starts(len(data) - length)
    spectrum_sum = np.zeros(length // 2 + 1)
    valid_count = 0
    boundary_scores = []
    edge_vars = []
    inner_vars = []
    for batch_starts in np.array_split(starts, int(np.ceil(len(starts) / 4))):
        block = data[batch_starts[:, None] + np.arange(length)]
        power = hann_power(block)
        total = power.sum(axis=1, keepdims=True)
        valid_count += int(np.count_nonzero(total > EPS))
        spectrum_sum += np.sum(power / np.where(total > EPS, total, np.inf), axis=(0, 2))
        if with_boundary:
            boundary_scores.append(boundary_score(block))
            remainder_squared = np.square(block - moving_average(block))
            edge_vars.append(np.mean(remainder_squared[:, -12:, :], axis=1))
            inner_vars.append(np.mean(remainder_squared[:, 12:-12, :], axis=1))
    if not valid_count:
        raise ValueError("No varying windows/channels")
    return spectrum_sum / valid_count, starts, boundary_scores, edge_vars, inner_vars


def write_rows(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def spectrum_rows(key, length, kind, spectrum):
    return [
        dict(dataset=key, scope=kind, fft_length=length, bin=k,
             cycles_per_sample=k/length, period_samples=length/k, mean_energy_share=value)
        for k, value in enumerate(spectrum) if k
    ]


def train_diagnostics(data, key, length, day, second):
    spectrum, starts, shocks, edge_vars, inner_vars = powers_by_window(data, length, True)
    context = min(4 * length, len(data))
    long_spectrum, long_starts, *_ = powers_by_window(data, context, False)
    frequencies = np.fft.rfftfreq(length)
    order = np.argsort(-spectrum[1:], kind="stable")[:3] + 1
    long_best = np.argmax(long_spectrum[1:]) + 1
    q1, q3 = np.quantile(np.concatenate(shocks), [.25, .75], axis=0)
    row = dict(dataset=key, channels=data.shape[1], train_rows=len(data), input_length=length,
               input_spectral_windows=len(starts), long_context=context, long_spectral_windows=len(long_starts),
               dominant_period_samples=length/order[0], dominant_bin_energy_share=spectrum[order[0]],
               second_bin_period_samples=length/order[1], third_bin_period_samples=length/order[2],
               top3_energy_share=spectrum[order].sum(), long_dominant_period_samples=context/long_best,
               long_dominant_bin_energy_share=long_spectrum[long_best],
               right12_ma25_remainder_to_interior_power=np.mean(edge_vars)/max(EPS,np.mean(inner_vars)),
               ref_period_a=day or "", ma25_a_gain=analytic_gain(day),
               ref_period_b=second or "", ma25_b_gain=analytic_gain(second))
    for band, (lo, hi) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:])):
        row[f"band_{band+1}_share"] = spectrum[(frequencies >= lo) & (frequencies < hi)].sum()
    return row, spectrum_rows(key, length, "lookback", spectrum) + spectrum_rows(
        key, context, "context_4x", long_spectrum), (q1, q3)


def plot_spectra(summary, spectra, path):
    fig, axes = plt.subplots(3, 3, figsize=(12.3, 8.35), layout="constrained")
    for (key, (_, label, _, day, second)), ax, row in zip(DATASETS.items(), axes.flat, summary):
        for col, scope, desc in ((0, "lookback", "lookback L"), (1, "context_4x", "train context 4L")):
            group = [record for record in spectra if record["dataset"] == key and record["scope"] == scope]
            ax.plot([item["period_samples"] for item in group],
                    [item["mean_energy_share"]*100 for item in group],
                    label=desc, lw=1.6, color=PALETTE[col], alpha=.92)
        for p in (day, second):
            if p:
                ax.axvline(p, color="#696568", lw=.9, linestyle="--", alpha=.8)
        ax.set(xscale="log", xlim=(2, row["long_context"] * 1.04), ylim=(0, None))
        ax.set_title(label, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.22)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", bbox_to_anchor=(.989, 1),
               frameon=False, ncol=2)
    fig.suptitle("Spectral power across training windows", x=.05, ha="left", fontweight="bold")
    fig.supxlabel("Period (samples, log scale). Dashed lines mark reference calendar periods.")
    fig.supylabel("Mean within-window energy per bin (%)")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def validation_arrays(directory, key, horizon, n_train, n_val, length, series):
    path = directory / f"{key}_{horizon}.npz"
    with np.load(path, allow_pickle=False) as contents:
        origins = contents["starts"]
        prediction = contents["preds"]
        truth = contents["truth"]
        metadata = tuple(int(contents[name]) for name in ("train_end", "val_end", "lookback", "horizon"))
    if (metadata != (n_train, n_val, length, horizon)
            or len(origins) == 0
            or prediction.shape != (len(origins), horizon, series.shape[1])
            or prediction.shape != truth.shape or np.any(origins < n_train)
            or np.any(origins + horizon > n_val)
            or np.any(np.diff(origins) <= 0)):
        raise ValueError(f"Invalid validation provenance or shape: {path}")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError(f"Nonfinite prediction/truth: {path}")
    for batch in np.array_split(np.arange(len(origins)), int(np.ceil(len(origins) / 4))):
        expected_truth = series[origins[batch, None] + np.arange(horizon)].astype(np.float32)
        np.testing.assert_allclose(truth[batch], expected_truth, atol=2e-6, rtol=1e-5, err_msg=str(path))
    return origins, prediction, truth


def lead_metrics(errors):
    return dict(rmse=float(np.sqrt(np.mean(np.square(errors), dtype=np.float64))),
                mse=float(np.mean(np.square(errors), dtype=np.float64)),
                mae=float(np.mean(np.abs(errors), dtype=np.float64)),
                bias_pred_minus_true=float(np.mean(errors, dtype=np.float64)))


def aggregate_power(block):
    result = np.zeros(block.shape[1]//2 + 1)
    centering_sq = 0.0
    count = 0
    for part in np.array_split(block, int(np.ceil(len(block) / 4))):
        result += hann_power(part).sum(axis=(0, 2))
        centering_sq += np.square(part.mean(axis=1)).sum(dtype=np.float64)
        count += len(part) * part.shape[2]
    return result / count, centering_sq / count


def residual_power_rows(key, horizon, short_horizon, errors, truth):
    rows = []
    for kind, index in (("first_common", slice(0, short_horizon)),
                        ("last_common", slice(-short_horizon, None)),
                        ("full_horizon", slice(None))):
        comparison = errors[:, index, :]
        signal = truth[:, index, :]
        ep, mean_sq = aggregate_power(comparison)
        yp, _ = aggregate_power(signal)
        frequencies = np.fft.rfftfreq(comparison.shape[1])
        for band, (lo, hi) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:])):
            in_band = (frequencies > 0) & (frequencies >= lo) & (frequencies < hi)
            n_bins = int(np.sum(in_band))
            err_power = ep[in_band].sum() / comparison.shape[1] if n_bins else np.nan
            truth_power = yp[in_band].sum() / comparison.shape[1] if n_bins else np.nan
            rows.append(dict(dataset=key, horizon=horizon, segment=kind, segment_length=comparison.shape[1],
                             band=band+1, cycles_per_sample_lo=lo, cycles_per_sample_hi=min(hi,.5), bins=n_bins,
                             residual_power=err_power, truth_power=truth_power,
                             residual_ac_share=ep[in_band].sum()/max(EPS,ep.sum()) if n_bins else np.nan,
                             residual_to_truth_power=err_power/truth_power if n_bins and truth_power > EPS else np.nan,
                             residual_slice_mean_square=mean_sq))
    return rows


def phase_row(key, horizon, per, prediction, truth):
    # Two observed cycles is an eligibility rule, not proof that the component is identifiable.
    fraction = np.exp(-2j * np.pi * np.arange(horizon) / per) * np.hanning(horizon)
    s = np.einsum("t,ntc->nc", fraction, prediction, optimize=True)
    z = np.einsum("t,ntc->nc", fraction, truth, optimize=True)
    centered_s = s - prediction.mean(axis=1) * fraction.sum()
    centered_z = z - truth.mean(axis=1) * fraction.sum()
    cross = np.vdot(centered_z, centered_s)
    p1, p2 = np.vdot(centered_s, centered_s).real, np.vdot(centered_z, centered_z).real
    coherence = abs(cross) ** 2 / (p1 * p2) if p1 * p2 > EPS else np.nan
    return dict(dataset=key, horizon=horizon, period_samples=per,
                cycles_in_horizon=horizon/per, normalized_cross_coherence=coherence,
                prediction_phase_minus_truth_radians=np.angle(cross),
                pred_truth_amplitude_ratio=np.sqrt(p1/p2) if p2 > EPS else np.nan)


def validation_diagnostics(data, key, bounds, thresholds, directory):
    n_train, n_val = bounds
    _, _, length, day, second = DATASETS[key]
    short, *_, max_horizon = horizon_grid(key)
    reference_origins = None
    residuals, band_power, phase = [], [], []
    for horizon in horizon_grid(key):
        origins, prediction, truth = validation_arrays(directory, key, horizon, n_train, n_val, length, data)
        errors = prediction - truth
        if reference_origins is None:
            reference_origins = origins.copy()
        if not np.array_equal(reference_origins, origins):
            raise ValueError(f"Validation origins differ across horizons in {key}")
        shocks = np.concatenate([boundary_score(data[subset[:, None] - length + np.arange(length)])
                                 for subset in np.array_split(origins, int(np.ceil(len(origins) / 4)))])
        low = shocks <= thresholds[0]
        high = shocks >= thresholds[1]
        indexed = {f"q{i+1}": part for i, part in enumerate(np.array_split(np.arange(horizon), 4))}
        common = 6 if key == "ili" else 24
        indexed.update(head_fixed=np.arange(common), tail_fixed=np.arange(horizon-common, horizon))
        cohorts = [(name, index, "all", None) for name, index in indexed.items()]
        cohorts += [("head_fixed", indexed["head_fixed"], "quiet_boundary", low),
                    ("head_fixed", indexed["head_fixed"], "active_boundary", high)]
        for label, index, cohort, mask in cohorts:
            segment = errors[:, index, :]
            selected = segment if mask is None else segment.transpose(0, 2, 1)[mask]
            residuals.append(dict(dataset=key, horizon=horizon, input_length=length, segment=label,
                                  cohort=cohort, lead_lo=index[0]+1, lead_hi=index[-1]+1,
                                  origins=len(origins), first_origin=origins[0], last_origin=origins[-1],
                                  common_legal_last_origin=n_val-max_horizon, channels=data.shape[1],
                                  observations=selected.size, **lead_metrics(selected)))
        band_power.extend(residual_power_rows(key, horizon, short, errors, truth))
        phase.extend(phase_row(key, horizon, p, prediction, truth)
                     for p in (day, second) if p and horizon >= 2 * p)
    return residuals, band_power, phase


def plot_residuals(residuals, path):
    fig, axes = plt.subplots(3, 3, figsize=(12.3, 8.35), layout="constrained")
    for (key, (_, label, *unused)), ax in zip(DATASETS.items(), axes.flat):
        for i, horizon in enumerate(horizon_grid(key)):
            group = [record for record in residuals if record["dataset"] == key
                     and record["horizon"] == horizon and record["segment"] in ("q1","q2","q3","q4")]
            ax.plot(np.arange(1,5), [item["rmse"] for item in group], marker="o",
                    markersize=3.5, lw=1.6, label=f"H={horizon}", color=PALETTE[i])
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xticks(np.arange(1,5), ["Q1","Q2","Q3","Q4"])
        ax.grid(axis="y", alpha=.22)
        if key in ("etth1","ili"):
            ax.legend(frameon=False, ncol=2, fontsize=7, loc="best")
    fig.suptitle("Frozen DLinear validation errors by lead quartile", x=.055, ha="left", fontweight="bold")
    fig.supxlabel("Forecast lead quartile within each horizon")
    fig.supylabel("RMSE (training-standardized units; independent panel scales)")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    results = args.output_root / "results"
    figures = args.output_root / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    summary, spectra, residuals, band_power, phase = [], [], [], [], []
    for key, (filename, _, length, day, second) in DATASETS.items():
        data, n_train, n_val = load_usable(args.dataset_dir / filename, key,
                                           include_validation=args.prediction_dir is not None)
        row, rows, threshold = train_diagnostics(data[:n_train], key, length, day, second)
        summary.append(row)
        spectra.extend(rows)
        if args.prediction_dir:
            new_residuals, new_bands, new_phase = validation_diagnostics(
                data, key, (n_train, n_val), threshold, args.prediction_dir)
            residuals.extend(new_residuals)
            band_power.extend(new_bands)
            phase.extend(new_phase)
        print(f"{key}: train={n_train}, validation_end={n_val}, channels={data.shape[1]}", flush=True)

    plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],
                         "font.size":11, "axes.spines.top":False, "axes.spines.right":False})
    write_rows(results / "train_spectral_summary.csv", summary)
    write_rows(results / "train_spectra.csv", spectra)
    plot_spectra(summary, spectra, figures / "train_spectra.png")
    if args.prediction_dir:
        write_rows(results / "validation_residual_leads.csv", residuals)
        write_rows(results / "validation_residual_bands.csv", band_power)
        write_rows(results / "validation_period_phase.csv", phase)
        plot_residuals(residuals, figures / "validation_errors.png")


if __name__ == "__main__":
    main()