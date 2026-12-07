"""CPU-only validation midpoint cases fixed before Stage3 objective selection.

Cases: ETTh2/H192, last channel; Exchange/H720, first channel. The midpoint
is floor((train_end + val_end - H)/2), the middle valid forecast origin.
This script reads CSV prefixes ending at val_end and exact validation weights.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent / "shared_benchmark"
CASES = (("etth2", 192, -1), ("exchange_rate", 720, 0))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(version, checkpoint, L, H, C):
    import torch
    spec = importlib.util.spec_from_file_location(version, ROUTE / "versions" / version / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.Model(L, H, C, "full").cpu().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def gradient_sensitivity(model, x, y):
    """Post-training validation sensitivity only: autograd, no optimizer/update."""
    import torch
    with torch.enable_grad():
        pred, penalty = model.training_step(x, y.unsqueeze(0))
        main = (pred[0]-y).square().mean()
        named = list(model.named_parameters())
        params = [p for _, p in named]
        gradients = {"main_MSE": torch.autograd.grad(main, params, retain_graph=True, allow_unused=True),
                     "auxiliary_plus_entropy": torch.autograd.grad(penalty, params, allow_unused=True)}
        output = {"scope": "Post-training derivative at this fixed validation origin; no optimizer or parameter updates; not a training trajectory."}
        for name, grads in gradients.items():
            output[name] = {prefix: sum(g.square().sum().item() for (pname, _), g in zip(named, grads)
                                        if pname.startswith(prefix) and g is not None)**.5
                            for prefix in ("seasonal", "trend", "phase_gain", "router")}
        return output


def collect(label, allow_incomplete=False):
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.preprocessing import StandardScaler
    contract = json.loads((SHARED / "data_contract.json").read_text(encoding="utf-8-sig"))
    records = []
    for dataset, H, chosen_channel in CASES:
        case = contract[dataset]
        L = case["lookback"]
        selected = SHARED / "stage3_runs" / label / "seed2021/full/weights" / f"{dataset}_{H}.pt"
        if not selected.is_file() and allow_incomplete:
            records.append({"dataset": dataset, "H": H, "pending": True})
            continue
        # nrows deliberately excludes all test rows; fit scaling to train only.
        frame = pd.read_csv(SHARED / "datasets" / case["file"], nrows=case["val_end"])
        frame.pop("date")
        names = frame.columns.tolist()
        raw = frame.to_numpy(dtype=np.float64)
        assert len(raw) == case["val_end"] and np.isfinite(raw).all()
        values = StandardScaler().fit(raw[:case["train_end"]]).transform(raw)
        origin = (case["train_end"] + case["val_end"] - H) // 2
        assert case["train_end"] <= origin and origin + H <= case["val_end"]
        x = torch.as_tensor(values[origin-L:origin], dtype=torch.float32).unsqueeze(0)
        y = torch.as_tensor(values[origin:origin+H], dtype=torch.float32)
        C = y.shape[1]
        channel = chosen_channel % C
        key = f"{dataset}_{H}"
        models = []
        for version, checkpoint in (
            ("v2_heterogeneous", ROUTE / "results/stage2/v2_heterogeneous/full/weights" / (key + ".pt")),
            ("v3_orthogonal_decorrelated", selected),
        ):
            model = load(version, checkpoint, L, H, C)
            prediction = model(x)[0]
            experts, gates = model._experts(x)[0], model._gates(x)[0]
            models.append({"version": version, "checkpoint": str(checkpoint),
                           "checkpoint_sha256": sha(checkpoint),
                           "model_sha256": sha(ROUTE / "versions" / version / "model.py"),
                           "prediction_selected_channel": prediction[:, channel].tolist(),
                           "gates_all_channels": gates.tolist(),
                           "periods": model.periods.tolist(),
                           "MSE_all_channels_this_origin": (prediction-y).square().mean().item(),
                           "MAE_all_channels_this_origin": (prediction-y).abs().mean().item(),
                           "expert_MSE_all_channels_this_origin": (experts-y.T[:, None, :]).square().mean((0, 2)).tolist(),
                           "gate_mean": gates.mean(0).tolist(),
                           "gate_max_mean": gates.max(-1).values.mean().item(),
                           "gate_entropy_mean": -(gates*gates.clamp_min(1e-8).log()).sum(-1).mean().item()})
            if version == "v3_orthogonal_decorrelated":
                models[-1]["gradient_sensitivity"] = gradient_sensitivity(model, x, y)
                supported = ((model.periods >= 3) & (model.periods <= L//2))
                effective = gates[:, 0] + (~supported).to(gates.dtype)*gates[:, 1]
                models[-1]["effective_fixed_level_mass_mean"] = effective.mean().item()
                models[-1]["effective_fixed_level_mass_by_channel"] = effective.tolist()
                models[-1]["anchor_duplicate_channel_fraction"] = (~supported).float().mean().item()
        records.append({"dataset": dataset, "H": H, "L": L, "origin": origin,
                        "validation_origin_range_inclusive": [case["train_end"], case["val_end"]-H],
                        "channel_index": channel, "channel_name": names[channel], "channel_names": names,
                        "history_selected_channel": x[0, :, channel].tolist(),
                        "target_selected_channel": y[:, channel].tolist(), "models": models})
    return {"split": "validation_only", "seed": 2021, "stage3_label": label,
            "coverage_complete": not any(c.get("pending", False) for c in records),
            "selection": "Cases, midpoint origins and channel indices fixed before objective selection; no posthoc error selection.",
            "normalization": "Per-channel training mean/std; CSV read is capped at val_end.",
            "scope": "Two individual origins are illustrative dependent trajectories, not aggregate accuracy estimates.",
            "cases": records}


def draw(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 3, figsize=(14.8, 7.1),
                                 gridspec_kw={"width_ratios": [2.25, 1, 1]}, layout="constrained")
        for row, case in enumerate(data["cases"]):
            if case.get("pending"):
                for ax in axes[row]:
                    ax.set_axis_off()
                    ax.text(.5, .5, f"{case['dataset']} / H{case['H']}\nPreselected case: checkpoint pending",
                            ha="center", va="center", transform=ax.transAxes)
                continue
            ax = axes[row, 0]
            H, L = case["H"], case["L"]
            shown = min(96, L)
            ax.plot(np.arange(-shown, 0), case["history_selected_channel"][-shown:], color="0.5", lw=1, label="Visible history")
            ax.plot(np.arange(H), case["target_selected_channel"], color="#222222", lw=1.2, label="Observed validation")
            for record, color, style, name in zip(case["models"], ("#D55E00", "#0072B2"), ("--", "-"), ("v2", "A_bal v3")):
                ax.plot(np.arange(H), record["prediction_selected_channel"], color=color, ls=style, lw=1.2, label=name)
            ax.axvline(-0.5, color="0.3", ls=":", lw=1)
            ax.set(title=f"{case['dataset']} / H{H} / {case['channel_name']} / origin {case['origin']}",
                   xlabel="Step from fixed validation origin", ylabel="Training-standardized value")
            ax.legend(loc="best", fontsize=8, frameon=False)
            for col, (record, name, experts) in enumerate(zip(case["models"], ("v2", "A_bal v3"),
                                                            (("Level", "Phase", "Trend"), ("Level", "Phase", "DLinear"))), 1):
                gate_ax = axes[row, col]
                gates = np.asarray(record["gates_all_channels"])
                im = gate_ax.imshow(gates, vmin=0, vmax=1, cmap="cividis", aspect="auto", interpolation="nearest")
                gate_ax.set_xticks(range(3), experts, rotation=30, ha="right")
                gate_ax.set_yticks(range(len(case["channel_names"])), case["channel_names"])
                title = f"{name}: channel gate weights\nmean level={gates[:,0].mean():.3f}"
                if "effective_fixed_level_mass_mean" in record:
                    title += f"; effective={record['effective_fixed_level_mass_mean']:.3f}"
                gate_ax.set_title(title)
                for channel in range(gates.shape[0]):
                    for expert in range(3):
                        gate_ax.text(expert, channel, f"{gates[channel,expert]:.2f}", ha="center", va="center", fontsize=7,
                                     color="white" if gates[channel,expert] < .5 else "black")
        fig.colorbar(im, ax=axes[:, 1:].ravel().tolist(), label="Convex gate weight", fraction=.025, pad=.025)
        fig.suptitle(f"Fixed validation midpoint cases | seed 2021 | selected objective: {data['stage3_label']}\n"
                     "Forecast traces use one preselected channel; heatmaps show every channel. v2/v3 nonlevel experts differ.", fontsize=11)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Root-selected Stage3 objective label; e.g. r3_s15")
    parser.add_argument("--available", action="store_true", help="Explicitly mark unfinished preselected cases as pending")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true", help="CPU model collection without plotting dependencies")
    mode.add_argument("--render-only", action="store_true", help="Render previously collected JSON without torch dependencies")
    args = parser.parse_args()
    out = ROUTE / "results/stage3/validation_router_cases.json"
    if args.render_only:
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["stage3_label"] == args.label
    else:
        import torch
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for this CPU-only diagnostic")
        torch.set_num_threads(2)
        with torch.no_grad():
            data = collect(args.label, args.available)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    figure = ROUTE / "figures/03_validation_router_cases.png"
    if not args.collect_only:
        draw(data, figure)
    print(json.dumps({"data": str(out), "figure": str(figure), "stage3_label": args.label,
                      "coverage_complete": data["coverage_complete"],
                      "origins": [[c["dataset"], c["H"], c.get("origin"), c.get("channel_name")] for c in data["cases"]]}))


if __name__ == "__main__":
    main()
