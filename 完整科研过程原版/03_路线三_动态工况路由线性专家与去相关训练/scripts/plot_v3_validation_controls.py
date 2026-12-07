"""Render the prespecified objective controls from validation-only paired JSON."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "results/stage3/validation_paired_summary.json").read_text(encoding="utf-8"))
design = json.loads((ROOT.parent / "shared_benchmark/stage3_design.json").read_text(encoding="utf-8"))
cases = design["r3"]["single_objective_and_routing_cases"]
datasets = [c.rsplit(":", 1)[0] for c in cases]
assert len(set(datasets)) == len(datasets), "one case per dataset required for this mapping"
metrics = ("MSE", "diff_mse", "high_complex_l1")
titles = ("Point MSE", "First-difference MSE", "High-frequency complex L1")
comparisons = data["matrix_comparisons"]
with (ROOT / "results/stage3/validation_factorial_cells.csv").open(encoding="utf-8", newline="") as f:
    cells = list(csv.DictReader(f))
arrays = []
for arch in ("dlinear", "r3"):
    objectives = (arch+"_freqonly_vs_mse", arch+"_diffonly_vs_mse",
                  "DLinear_joint_vs_mse" if arch == "dlinear" else "A_bal_joint_vs_mse")
    matrices = []
    for metric in metrics:
        matrix = np.full((3, len(cases)), np.nan)
        for row, objective in enumerate(objectives):
            comparison = comparisons[objective]
            present = {k.rsplit("_", 1)[0] for k in comparison["cases"]}
            for col, dataset in enumerate(datasets):
                # The joint main matrix contains other horizons; select its exact
                # prespecified case from the per-cell CSV rather than averaging it.
                if row == 2:
                    key = cases[col].replace(":", "_")
                    label = "dlinear_s11" if arch == "dlinear" else "r3_s11"
                    baseline = "v0_mse" if arch == "dlinear" else "r3_mse"
                    selected = {r["label"]: float(r[metric]) for r in cells if r["case"] == key}
                    if baseline in selected and label in selected:
                        matrix[row, col] = 100*(1-selected[label]/selected[baseline])
                elif dataset in present:
                    matrix[row, col] = comparison[metric]["by_dataset"][dataset]
        matrices.append(matrix)
    arrays.append(matrices)

with plt.rc_context({"font.size": 9}):
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), layout="constrained")
    for col, metric in enumerate(metrics):
        values = np.concatenate([row[col].ravel() for row in arrays])
        limit = max(1.0, np.nanmax(np.abs(values)))
        cmap = matplotlib.colormaps["BrBG"].copy()
        cmap.set_bad("#dddddd")
        for row, name in enumerate(("DLinear", "A_bal")):
            ax = axes[row, col]
            matrix = arrays[row][col]
            image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest", aspect="auto")
            ax.set_xticks(range(len(cases)), [c.replace(":", "\nH") for c in cases], fontsize=8)
            ax.set_yticks(range(3), ("FFT L1 only", "Diff L1 only", "Joint FFT+Diff"))
            ax.set_title(f"{name}: {titles[col]}")
            for i in range(3):
                for j in range(len(cases)):
                    value = matrix[i, j]
                    text = "pending" if not np.isfinite(value) else f"{value:+.2f}%"
                    ax.text(j, i, text, ha="center", va="center", fontsize=8,
                            color="white" if np.isfinite(value) and abs(value) > .65*limit else "black")
        fig.colorbar(image, ax=axes[:, col].tolist(), orientation="horizontal", fraction=.06,
                     label="Relative error reduction vs same-method MSE (%)")
    fig.suptitle("Prespecified validation objective controls | seed 2021\n"
                 "Positive = lower error; negative = worse. Same column scale across methods; pending cells remain gray.", fontsize=12)
    output = ROOT / "figures/03_validation_objective_controls.png"
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    print(output)

with plt.rc_context({"font.size": 9}):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout="constrained")
    controls = ("uniform", "constant", "shuffled_stats")
    for col, metric in enumerate(metrics):
        matrix = np.full((3, len(cases)), np.nan)
        for row, control in enumerate(controls):
            comparison = data["routing_comparisons"]["full_vs_"+control]
            present = {k.rsplit("_", 1)[0] for k in comparison["cases"]}
            for j, dataset in enumerate(datasets):
                if dataset in present:
                    matrix[row, j] = comparison[metric]["by_dataset"][dataset]
        limit = max(1.0, np.nanmax(np.abs(matrix)))
        cmap = matplotlib.colormaps["BrBG"].copy()
        cmap.set_bad("#dddddd")
        ax = axes[col]
        image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
        ax.set(title=titles[col])
        ax.set_yticks(range(3), ("Full vs uniform", "Full vs constant", "Full vs donor stats"))
        ax.set_xticks(range(len(cases)), [c.replace(":", "\nH") for c in cases], fontsize=8)
        for i in range(3):
            for j in range(len(cases)):
                value = matrix[i, j]
                text = "pending" if not np.isfinite(value) else f"{value:+.2f}%"
                ax.text(j, i, text, ha="center", va="center", fontsize=8,
                        color="white" if np.isfinite(value) and abs(value) > .65*limit else "black")
        fig.colorbar(image, ax=ax, orientation="horizontal", fraction=.08,
                     label="Full-router error reduction vs control (%)")
    fig.suptitle("Prespecified A_bal routing controls | joint objective | seed 2021\n"
                 "Positive = full router better; negative = control better. Experts and auxiliary supervision are shared.", fontsize=12)
    output = ROOT / "figures/03_validation_routing_controls.png"
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    print(output)
