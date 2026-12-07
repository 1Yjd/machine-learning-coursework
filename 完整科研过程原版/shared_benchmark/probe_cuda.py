"""Bounded CUDA correctness and data-path probe on GPU 2 or 3."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys


def smi(*options):
    return subprocess.check_output(["nvidia-smi", *options, "--format=csv,noheader,nounits"], text=True)


def current_cards():
    rows = csv.reader(io.StringIO(smi("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free,driver_version")), skipinitialspace=True)
    uuids = set(smi("--query-compute-apps=gpu_uuid").split())
    return {int(i): {"uuid": uuid, "utilization_percent": int(util), "used_mib": int(used),
                     "free_mib": int(free), "driver": driver, "compute_context": uuid in uuids}
            for i, uuid, util, used, free, driver in rows if int(i) in (2, 3)}


MIN_FREE_MIB = 8000
MAX_PROCESS_MIB = 2048


def require_capacity(index):
    if index not in (2, 3):
        raise ValueError("Only GPUs 2 and 3 are authorized")
    card = current_cards()[index]
    if card["free_mib"] < MIN_FREE_MIB:
        raise RuntimeError(f"GPU {index} has {card['free_mib']} MiB free")
    buses = [(bus.strip(), int(i)) for i, bus in csv.reader(io.StringIO(
        smi("--query-gpu=index,pci.bus_id")), skipinitialspace=True)]
    if [i for _, i in sorted(buses)] != sorted(i for _, i in buses):
        raise RuntimeError("CUDA PCI bus order does not match nvidia-smi ordinals")
    return card


def check_binding(index, torch):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(index) or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Expected explicit PCI-ordered binding")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")
    total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(1280 / total_mib, 0)


def verify_process_memory():
    rows = csv.reader(io.StringIO(smi("--query-compute-apps=pid,used_memory")), skipinitialspace=True)
    allocated = [int(memory) for pid, memory in rows if pid.strip() == str(os.getpid())]
    if not allocated:
        raise RuntimeError("NVML cannot account for the CUDA process")
    used = sum(allocated)
    if used >= MAX_PROCESS_MIB:
        raise RuntimeError(f"Physical process memory {used} MiB reached the 2 GiB ceiling")
    return used


def exercise(shared, use_cuda, index=None):
    import torch

    torch.set_num_threads(1)
    if use_cuda:
        check_binding(index, torch)
    device = "cuda:0" if use_cuda else "cpu"
    x = torch.arange(16, device=device, dtype=torch.float32)
    torch.testing.assert_close(x @ x, torch.tensor(1240., device=device))
    fft = torch.fft.rfft(x)
    torch.testing.assert_close(torch.fft.irfft(fft, n=x.numel()), x, atol=1e-6, rtol=1e-6)
    if use_cuda:
        torch.cuda.synchronize()
    contract = json.loads((shared / "data_contract.json").read_text(encoding="utf-8"))
    columns = {}
    for name, cfg in contract.items():
        with (shared / "datasets" / cfg["file"]).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            header, first = next(reader), next(reader)
            if header[0] != "date" or len(header) != len(first):
                raise ValueError("Malformed dataset header or sample: " + name)
            columns[name] = len(header) - 1
    with (shared / "main_table_results.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(dataset, h) for dataset, cfg in contract.items() for h in cfg["horizons"]}
    actual = {(row["dataset"], int(row["horizon"])) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Incomplete baseline table")
    print(json.dumps({"device": device, "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
                      "python": sys.version.split()[0], "torch": torch.__version__,
                      "torch_cuda_build": torch.version.cuda, "tensor": "pass", "fft": "pass",
                      "gpu_index": index, "physical_process_mib": verify_process_memory() if use_cuda else None,
                      "dataset_columns": columns, "baseline_configs": len(rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", type=int, choices=(2, 3), default=2)
    mode.add_argument("--cpu", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    shared = Path(__file__).resolve().parent
    if args.cpu:
        exercise(shared, False)
    elif args.child:
        exercise(shared, True, args.gpu)
    else:
        card = dict(require_capacity(args.gpu))
        card.pop("uuid", None)
        print(json.dumps({"bound_physical_gpu_index": args.gpu, **card}), flush=True)
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(args.gpu),
               "PYTHONDONTWRITEBYTECODE": "1", "CUDA_CACHE_DISABLE": "1"}
        subprocess.run([sys.executable, __file__, "--gpu", str(args.gpu), "--child"],
                       env=env, check=True, timeout=45)


if __name__ == "__main__":
    main()
