"""Run CPU-only contract, phase and channel-dependence checks."""
import importlib.util
import math
from pathlib import Path
from time import perf_counter

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_model(version):
    spec = importlib.util.spec_from_file_location(version, ROOT / "versions" / version / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


def check_v1():
    cls = load_model("v1_lowrank")
    for length in (104, 336):
        t = torch.arange(length) * (2 * math.pi / 24)
        phases = torch.stack((t.cos(), t.sin()))
        m = cls(length, 24, 7)
        response = m.embed(phases)[:, :2].detach()
        singular = torch.linalg.svdvals(response)
        assert singular.min() > .9 and singular.max() < 1.1
        print("phase_response", length, response.tolist(), "singular_values", singular.tolist())
    for variant in ("full", "self_only", "uniform", "base_only"):
        m = cls(336, 96, 7, variant)
        x = torch.randn(2, 336, 7)
        torch.testing.assert_close(m(x), m.backbone(x.transpose(1, 2)).transpose(1, 2))
        with torch.no_grad():
            m.decode.weight.normal_(0, .05)
        y = m(x)
        changed = x.clone()
        changed[:, :, 1:] += 3
        diff = (m(changed)[:, :, 0] - y[:, :, 0]).abs().max().item()
        assert (diff == 0) == (variant in {"self_only", "base_only"})
        assert all(v.shape == (2,) for v in m.diagnostics(x).values())
        y.square().mean().backward()
        print("peer_perturbation", variant, diff)
    wide = cls(336, 720, 862)
    assert wide(torch.randn(1, 336, 862)).shape == (1, 720, 862)
    print("wide_shape", [1, 720, 862], "parameters", sum(p.numel() for p in wide.parameters()))


def check_v2():
    cls = load_model("v2_protected")
    model = cls(104, 60, 7)
    series = torch.randn(676, 7)
    info = model.calibrate(series, 32)
    print("ili_like_split", info)
    n = len(series)
    lo, mid, hi = info["holdout_label_edges"]
    assert hi == n
    for (first, last), left, right in zip(info["first_last_sampled_origins"],
                                         (104, lo, mid), (lo, mid, hi)):
        assert first >= left and last + 60 <= right
    weak = model.weak_mask.clone()
    gain = model.reliability_mean.clone()
    model.calibrate(series * 2.7 + 4.2, 32)
    torch.testing.assert_close(model.reliability_mean, gain, atol=1e-5, rtol=1e-4)
    assert torch.equal(weak, model.weak_mask)
    x = series[:208].view(2, 104, 7)
    base = model.backbone(x.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(model(x), base)
    model(x).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.decode.weight.grad.abs().max() > 0
    with torch.no_grad():
        model.decode.weight.normal_(0, .05)
    for mode in ("closed", "open", "full", "no_reliability", "no_affinity", "no_magnitude"):
        restored = cls(104, 60, 7, mode)
        restored.load_state_dict(model.state_dict())
        pred = restored(x)
        diag = restored.diagnostics(x)
        assert all(v.shape == (2,) and torch.isfinite(v).all() for v in diag.values())
        if mode == "closed":
            torch.testing.assert_close(pred, base)
        if mode == "open":
            own, _, _, correction = restored.components(x)
            torch.testing.assert_close(pred.transpose(1, 2), own + correction)
        if mode == "full":
            torch.testing.assert_close(pred, model(x))
        print("gate", mode, float(diag["gate_mean"].mean()))
    start = perf_counter()
    wide = cls(336, 720, 862)
    wide_info = wide.calibrate(torch.randn(12280, 862), 32)
    print("wide_cal_seconds", perf_counter() - start, "origin_counts", wide_info["sampled_origin_counts"])
    assert wide(torch.randn(1, 336, 862)).shape == (1, 720, 862)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    check_v1()
    check_v2()
