"""Verify the released Stage 2 matrix and summarize paired outcomes."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared_benchmark"
PAIRS = (("v1_spectral", "v2_bridge"), ("v1_lowrank", "v2_protected"), ("v1_router", "v2_heterogeneous"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gain(ref, new, metric):
    return 100.0 * (1.0 - new[metric] / ref[metric])


def between(ref, new, metric):
    cases = list(ref)
    values = [(case, gain(ref[case], new[case], metric)) for case in cases]
    deltas = [v for _, v in values]
    return {"mean_gain_pct": mean(deltas), "median_gain_pct": median(deltas),
            "improved": sum(v > 1e-5 for v in deltas), "degraded": sum(v < -1e-5 for v in deltas),
            "ties": sum(abs(v) <= 1e-5 for v in deltas),
            "best": max(values, key=lambda row: row[1]), "worst": min(values, key=lambda row: row[1]),
            "mean_absolute_value_before": mean(ref[case][metric] for case in cases),
            "mean_absolute_value_after": mean(new[case][metric] for case in cases)}


def load(path, phase, expected):
    folder = path / "full" / phase
    data = {p.stem: read(p) for p in folder.glob("*.json")}
    assert set(data) == set(expected), (path, phase, set(expected) - set(data))
    for case, row in data.items():
        c, h = expected[case]
        first, end = (c["train_end"], c["val_end"]) if phase == "validation" else (c["val_end"], c["test_end"])
        expected_windows = end - first - h + 1
        assert row["seed"] == 2021 and row["windows"] == expected_windows and row["horizon"] == h, row
        for k in ("MSE", "MAE", "inference_ms_per_microbatch"):
            assert math.isfinite(row[k]) and row[k] >= 0, row
        assert row["gpu"] in (2, 3) and row["gpu_free_at_start_mib"] >= 8000, row
        assert 0 < row["physical_peak_mib"] < 2048, row
    return data


def write_json(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    contract = read(SHARED / "data_contract.json")
    expected = {f"{name}_{h}": (c, h) for name, c in contract.items() for h in c["horizons"]}
    assert len(expected) == 36
    for c in contract.values():
        h = hashlib.sha256()
        with (SHARED / "datasets" / c["file"]).open("rb") as f:
            for data in iter(lambda: f.read(1024*1024), b""):
                h.update(data)
        assert h.hexdigest() == c["sha256"].lower(), c["file"]
    phases = ("validation", "test")
    baseline = {phase: load(SHARED / "stage2_v0", phase, expected) for phase in phases}
    result = {"seed": 2021, "configs": 36, "routes": {}}
    with (SHARED / "main_table_results.csv").open(encoding="utf-8-sig", newline="") as doc:
        raw = {f"{r['dataset']}_{r['horizon']}": r for r in csv.DictReader(doc)}
    assert len(raw) == 36
    result["v0_archive_max_absolute_difference"] = {
        m: max(abs(row[m] - float(raw[case][m])) for case, row in baseline["test"].items())
        for m in ("MSE", "MAE")}
    flat = []
    for i, (v1, v2) in enumerate(PAIRS, 1):
        route, = ROOT.glob(f"0{i}_路线*")
        base = route / "results" / "stage2"
        values = {phase: {name: load(base/name, phase, expected) for name in (v1, v2)} for phase in phases}
        report = result["routes"][str(i)] = {
            "name": route.name, "versions": [v1, v2], "memory_peak_mib": {},
            "diagnostic_retrains": {}, "paired": {},
        }
        for name in (v1, v2):
            for key in expected:
                a,b = values["validation"][name][key], values["test"][name][key]
                assert (a["code_sha256"],a["checkpoint_sha256"])==(b["code_sha256"],b["checkpoint_sha256"]), key
            validation = values["validation"][name]
            report["memory_peak_mib"][name] = max(values[p][name][key]["physical_peak_mib"]
                                                  for p in phases for key in expected)
        for phase in phases:
            report["paired"][phase] = {}
            for label, first, second in [("v1_vs_v0", baseline[phase], values[phase][v1]),
                                         ("v2_vs_v0", baseline[phase], values[phase][v2]),
                                         ("v2_vs_v1", values[phase][v1], values[phase][v2])]:
                stats = {m: between(first, second, m) for m in ("MSE", "MAE")}
                report["paired"][phase][label] = stats
                for m, numbers in stats.items():
                    flat.append({"route": i, "split": phase, "comparison": label, "metric": m, **numbers})
        if i == 1:
            scope = {"weather_96", "ettm2_720", "electricity_96", "exchange_rate_720"}
            for v in ("no_bridge", "no_tail"):
                folder = base/v2/v/"validation"
                control = {p.stem:read(p) for p in folder.glob("*.json")}
                assert set(control) == scope, (v, control.keys())
                report["diagnostic_retrains"][v] = {k: {
                    "MSE": row["MSE"], "first_MSE": row["first_mse"],
                    "full_MSE": values["validation"][v2][k]["MSE"],
                    "full_first_MSE": values["validation"][v2][k]["first_mse"]} for k,row in control.items()}
        write_json(base/"stage2_paired_summary.json",report)
    write_json(SHARED/"stage2_final_summary.json",result)
    with (SHARED/"stage2_final_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
