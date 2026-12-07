"""Create test-release records only after complete, frozen development evidence."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from stage2_runner import SHARED, ROOT, identity, file_sha, read_json, write_json, checkpoint_for

NAMES = (
    ("v1_spectral", "v2_bridge"),
    ("v1_lowrank", "v2_protected"),
    ("v1_router", "v2_heterogeneous"),
)


def verify(directory, version, cases):
    validation = directory / "full" / "validation"
    from stage2_runner_eager import identity as eager_identity
    source_hash = (eager_identity(version) if version and version.name in ("v1_spectral", "v1_lowrank")
                   else identity(version))
    records = {}
    if {p.stem for p in validation.glob("*.json")} != set(cases):
        raise ValueError(f"Expected all 36 validation rows: {validation}")
    for key, (dataset, horizon, window_count) in cases.items():
        value = read_json(validation / (key + ".json"))
        checkpoint = (directory / "full" / "weights" / (key + ".pt")
                      if version is not None else checkpoint_for(ROOT / "00_前期小改进_冻结模型滚动误差校正" /
                                                                "DLinear-ETTh1", dataset, horizon))
        if value["seed"] != 2021 or value["windows"] != window_count:
            raise ValueError(f"Invalid validation scope {key}")
        checkpoint_hash = file_sha(checkpoint)
        if value["code_sha256"] != source_hash or value["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Frozen artifact differs from validation: {directory}/{key}")
        records[key] = checkpoint_hash
    return {"code_sha256": source_hash, "checkpoints": records, "protocol": "stage2_36x_seed2021"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true",
                        help="Write locks after all three validation-only logs have been reviewed")
    args = parser.parse_args()
    cfgs = read_json(SHARED / "data_contract.json")
    cases = {f"{name}_{h}": (name, h, cfg["val_end"] - cfg["train_end"] - h + 1)
             for name, cfg in cfgs.items() for h in cfg["horizons"]}
    assert len(cases) == 36
    jobs = [(SHARED / "stage2_v0", None, None)]
    for index, versions in enumerate(NAMES, 1):
        route, = sorted(ROOT.glob(f"0{index}_路线*"))
        ledger = route / "docs" / "02_Idea推演与版本迭代日志_v0_to_v3.md"
        if not ledger.is_file():
            raise FileNotFoundError(ledger)
        for name in versions:
            jobs.append((route / "results" / "stage2" / name, route / "versions" / name, file_sha(ledger)))
    locks = [(directory / "test_release.json", {**verify(directory, version, cases),
                                                "validation_development_log_sha256": ledger_hash})
             for directory, version, ledger_hash in jobs]
    if args.release:
        for path, record in locks:
            if path.exists():
                stored = read_json(path)
                if any(stored[key] != value for key, value in record.items()):
                    raise FileExistsError(path)
            else:
                write_json(path, {"utc_release": datetime.now(timezone.utc).isoformat(), **record})
    print("Validated", len(locks), "complete version manifests.", "Released." if args.release else "")
    

if __name__ == "__main__":
    main()
