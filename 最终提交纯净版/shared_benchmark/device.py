"""CUDA binding and memory checks."""
import csv
import io
import os
import subprocess

MIN_FREE_MIB = 8000
MAX_PROCESS_MIB = 2048

def smi(*options):
    return subprocess.check_output(["nvidia-smi", *options, "--format=csv,noheader,nounits"], text=True)


def current_cards():
    rows = csv.reader(io.StringIO(smi("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free,driver_version")), skipinitialspace=True)
    uuids = set(smi("--query-compute-apps=gpu_uuid").split())
    return {int(i): {"uuid": uuid, "utilization_percent": int(util), "used_mib": int(used),
                     "free_mib": int(free), "driver": driver, "compute_context": uuid in uuids}
            for i, uuid, util, used, free, driver in rows if int(i) in (2, 3)}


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
