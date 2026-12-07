"""Validation-only route3 paired summary, keeping incomplete matrices explicit."""
import argparse
import csv
import json
from pathlib import Path
import statistics

ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent / "shared_benchmark"
RUNS = SHARED / "stage3_runs"
METRICS = ("MSE", "MAE", "diff_mse", "high_complex_l1")


def records(label, seed=2021, variant="full"):
    folder = RUNS / label / f"seed{seed}" / variant / "validation"
    return {p.stem: json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(folder.glob("*.json"))}


def paired(a, b, metrics=METRICS):
    keys = sorted(a.keys() & b.keys())
    if any(a[k]["windows"] != b[k]["windows"] for k in keys):
        raise ValueError("Paired validation records have different origin counts")
    result = {"matched_settings": len(keys), "cases": keys}
    for metric in metrics:
        gain = [100 * (1 - b[k][metric] / a[k][metric]) for k in keys]
        result[metric] = {"mean_relative_improvement_percent": statistics.mean(gain) if gain else None,
                          "median_relative_improvement_percent": statistics.median(gain) if gain else None,
                          "improved": sum(v > 0 for v in gain), "degraded": sum(v < 0 for v in gain)}
        result[metric]["by_dataset"] = {
            dataset: statistics.mean(100 * (1 - b[k][metric] / a[k][metric])
                                     for k in keys if k.rsplit("_", 1)[0] == dataset)
            for dataset in sorted({k.rsplit("_", 1)[0] for k in keys})}
    return result


def seed_consistency(by_seed, baseline, candidate, cases):
    result = {"matched_settings": len(cases)}
    for metric in METRICS:
        values = {k: [100*(1-groups[candidate][k][metric]/groups[baseline][k][metric])
                       for groups in by_seed.values()] for k in sorted(cases)}
        result[metric] = {"all_three_improve": sum(all(v > 0 for v in row) for row in values.values()),
                          "all_three_degrade": sum(all(v < 0 for v in row) for row in values.values()),
                          "all_three_equal": sum(all(v == 0 for v in row) for row in values.values()),
                          "improvement_percent_by_case_seed2021_2022_2023": values}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="s11")
    args = parser.parse_args()
    labels = ("v0_mse", "r3_mse", "dlinear_"+args.tag, "r3_"+args.tag)
    groups = {label: records(label) for label in labels}
    expected = json.loads((SHARED / "data_contract.json").read_text(encoding="utf-8-sig"))
    cases = sorted(f"{d}_{h}" for d, v in expected.items() for h in v["horizons"])
    complete = all(set(group) == set(cases) for group in groups.values())
    output = {"split": "validation_only", "matrix_complete_36_each": complete,
              "counts": {label: len(group) for label, group in groups.items()},
              "interpretation": "Positive paired improvement means lower error. Settings are equally weighted; overlapping windows are not independent replicates.",
              "matrix_comparisons": {}, "matched_seed_comparisons": {}, "routing_comparisons": {}}
    output["resources_main_seed"] = {
        label: {"completed_settings": len(group),
                "total_train_seconds": sum(row["train_seconds"] for row in group.values()),
                "max_train_allocated_mib": max((row["train_peak_mib"] for row in group.values()), default=None),
                "max_sampled_physical_mib": max((row["physical_peak_mib"] for row in group.values()), default=None),
                "median_native_inference_ms_per_window": statistics.median(
                    row["inference_ms_per_microbatch"]/row["microbatch"] for row in group.values()) if group else None,
                "inference_scope": "Native per-method microbatch timing divided by batch size; descriptive, not a matched-throughput benchmark."}
        for label, group in groups.items()}
    historical = {p.stem: json.loads(p.read_text(encoding="utf-8-sig"))
                  for p in (ROUTE / "results/stage2/v2_heterogeneous/full/validation").glob("*.json")}
    output["historical_v2_validation_comparison"] = {
        "scope": "Historical version comparison, not an isolated architecture/auxiliary-loss ablation; Stage2 has no matching diff-MSE/high-complex-L1 diagnostic.",
        "A_bal_mse_vs_v2": paired(historical, groups["r3_mse"], ("MSE", "MAE")),
        "A_bal_joint_vs_v2": paired(historical, groups["r3_"+args.tag], ("MSE", "MAE"))}
    for name, a, b in (("architecture_under_mse", labels[0], labels[1]),
                       ("DLinear_joint_vs_mse", labels[0], labels[2]),
                       ("A_bal_joint_vs_mse", labels[1], labels[3]),
                       ("A_bal_joint_vs_DLinear_joint", labels[2], labels[3]),
                       ("A_bal_joint_vs_DLinear_mse", labels[0], labels[3])):
        output["matrix_comparisons"][name] = paired(groups[a], groups[b])
    for seed in (2021, 2022, 2023):
        per_seed = {label: records(label, seed) for label in labels}
        output["matched_seed_comparisons"][str(seed)] = {
            "architecture_under_mse": paired(per_seed[labels[0]], per_seed[labels[1]]),
            "A_bal_joint_vs_mse": paired(per_seed[labels[1]], per_seed[labels[3]]),
            "A_bal_joint_vs_DLinear_joint": paired(per_seed[labels[2]], per_seed[labels[3]]),
            "A_bal_joint_vs_DLinear_mse": paired(per_seed[labels[0]], per_seed[labels[3]])}
    design = json.loads((SHARED / "stage3_design.json").read_text(encoding="utf-8-sig"))
    by_seed = {seed: {label: records(label, seed) for label in labels} for seed in (2021, 2022, 2023)}
    planned8 = {c.replace(":", "_") for c in design["r3"]["extra_matrix_seed_cases"]}
    common8 = planned8.intersection(*(set(group) for seed in by_seed.values() for group in seed.values()))
    planned24 = {f"{d}_{h}" for d in design["rep_datasets"] for h in expected[d]["horizons"]}
    common24 = planned24.intersection(*(set(seed[label]) for seed in by_seed.values() for label in (labels[0], labels[3])))
    output["same_settings_across_three_seeds"] = {
        "factorial_common_cases": sorted(common8), "factorial_expected": len(planned8),
        "main_common_cases": sorted(common24), "main_expected": len(planned24),
        "factorial_complete": common8 == planned8, "main_complete": common24 == planned24,
        "factorial_per_seed": {}, "main_per_seed": {}}
    common = output["same_settings_across_three_seeds"]
    for seed, groups_seed in by_seed.items():
        restricted8 = {label: {k: group[k] for k in common8} for label, group in groups_seed.items()}
        common["factorial_per_seed"][str(seed)] = {
            name: paired(restricted8[a], restricted8[b]) for name, a, b in (
                ("architecture_under_mse", labels[0], labels[1]),
                ("DLinear_joint_vs_mse", labels[0], labels[2]),
                ("A_bal_joint_vs_mse", labels[1], labels[3]),
                ("A_bal_joint_vs_DLinear_joint", labels[2], labels[3]))}
        common["main_per_seed"][str(seed)] = paired(
            {k: groups_seed[labels[0]][k] for k in common24},
            {k: groups_seed[labels[3]][k] for k in common24})
    common["main_consistency"] = seed_consistency(by_seed, labels[0], labels[3], common24)
    common["factorial_consistency"] = {
        name: seed_consistency(by_seed, a, b, common8) for name, a, b in (
            ("architecture_under_mse", labels[0], labels[1]),
            ("DLinear_joint_vs_mse", labels[0], labels[2]),
            ("A_bal_joint_vs_mse", labels[1], labels[3]),
            ("A_bal_joint_vs_DLinear_joint", labels[2], labels[3]))}
    full = groups[labels[3]]
    for variant in ("uniform", "constant", "shuffled_stats"):
        output["routing_comparisons"]["full_vs_"+variant] = paired(records(labels[3], variant=variant), full)
    for architecture, baseline in (("dlinear", groups[labels[0]]), ("r3", groups[labels[1]])):
        for suffix in ("freqonly", "diffonly"):
            output["matrix_comparisons"][architecture+"_"+suffix+"_vs_mse"] = paired(baseline, records(architecture+"_"+suffix))
    for architecture, baseline, joint in (("DLinear", groups[labels[0]], groups[labels[2]]),
                                         ("A_bal", groups[labels[1]], groups[labels[3]])):
        matched = sorted(baseline.keys() & joint.keys())
        passes = [k for k in matched if joint[k]["MSE"] <= 1.005*baseline[k]["MSE"]
                  and (joint[k]["diff_mse"] < baseline[k]["diff_mse"]
                       or joint[k]["high_complex_l1"] < baseline[k]["high_complex_l1"])]
        output[architecture+"_per_case_structural_acceptance"] = {"passed": len(passes), "evaluated": len(matched), "accepted_cases": passes}
    destination = ROUTE / "results/stage3/validation_paired_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with destination.with_name("validation_factorial_cells.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["case", "label", *METRICS, "gate_mass_0", "gate_mass_1", "gate_mass_2", "gate_entropy", "channel_gate_max"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in cases:
            for label, group in groups.items():
                if key in group:
                    row = group[key]
                    diag = row.get("model_diagnostics", {})
                    writer.writerow({"case": key, "label": label, **{m: row[m] for m in METRICS},
                                     **{m: diag.get(m, "") for m in fields[6:]}})
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
