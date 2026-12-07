"""CPU contract checks, synthetic representation probes, and channel scaling."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace

import torch


ROUTE = Path(__file__).resolve().parents[1]
SHARED = ROUTE.parent / "shared_benchmark"
sys.path.insert(0, str(SHARED))
from validation_v0 import checkpoint_for, load_model_class


def get_cls():
    spec = importlib.util.spec_from_file_location("v3_channels", ROUTE / "versions/v3_lag_stabilized/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def write_rows(name, rows):
    with (ROUTE / "results" / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_model(cls):
    archive = next(ROUTE.parent.glob("00_*/DLinear-ETTh1"))
    x = torch.randn(3, 104, 7)
    baseline = load_model_class(archive)(SimpleNamespace(seq_len=104, pred_len=60, enc_in=7, individual=False))
    state = torch.load(checkpoint_for(archive, "ili", 60), weights_only=True, map_location="cpu")
    baseline.load_state_dict(state)
    expected = baseline(x).detach()
    checks = []
    for variant in ("full", "zero_shift", "self_only", "unprotected"):
        m = cls(104, 60, 7, variant)
        m.anchor_dlinear(state)
        assert torch.equal(m(x), expected)
        y = m(x)
        (y.square().mean() + m.training_penalty(x)).backward()
        assert m.decode.weight.grad.abs().max() > 0
        assert all(p.grad.isfinite().all() for p in m.parameters() if p.grad is not None)
        assert (m.Linear_Seasonal.weight.grad is None) == (variant != "unprotected")
        with torch.no_grad():
            m.decode.weight.normal_(0, .2)
            m.eval()
            out = m(x)
            changed = x.clone()
            changed[:, :, 1:] = changed[:, :, 1:].flip([1])
            effect = (m(changed)[:, :, 0] - out[:, :, 0]).abs().max().item()
            assert (effect == 0) == (variant == "self_only")
            stats = m.diagnostics(x)
            assert all(v.shape == (3,) and v.isfinite().all() for v in stats.values())
            m.gate_multiplier.zero_()
            closed_error = (m(x) - expected).abs().max().item()
            if variant != "unprotected":
                assert closed_error == 0
                assert stats["relative_correction_max"].max() <= 1
        # Evaluate views against an independent chronological slicing implementation.
        views = m.local_views(x.transpose(1, 2))
        error = 0.
        for j, (b, d) in enumerate(m.view_specs):
            xx = x[:, 104-d-16*b:104-d].transpose(1, 2).reshape(3, 7, 16, b).mean(-1)
            correct = xx - xx.mean(-1, keepdim=True)
            error = max(error, (views[:, :, j] - correct).abs().max().item())
        assert error < 2e-5
        checks.append(dict(variant=variant, initial_anchor_max_abs=0, gate_zero_max_abs=closed_error,
                           peer_reversal_max_abs=effect, reference_view_max_abs=error,
                           largest_abs_correction_over_scale=float(stats["relative_correction_max"].max())))
    write_rows("stage3_contract_checks.csv", checks)


def scale(cls):
    rows = []
    for c in (7, 21, 321, 862):
        model = cls(336, 720, c)
        x = torch.randn(1, 336, c)
        with torch.inference_mode():
            for _ in range(4):
                model(x)
            samples = []
            for _ in range(15):
                tic = perf_counter()
                model(x)
                samples.append(1e3 * (perf_counter() - tic))
        # Unique CPU backing storages retained by autograd at B=1.
        # Includes weights, distinguishes aliased views, excludes allocator and backend workspaces.
        storages = {}
        def pack(tensor):
            s = tensor.untyped_storage()
            storages[s.data_ptr()] = s.nbytes()
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = model(x)
            (out.square().mean() + model.training_penalty(x)).backward()
        rows.append(dict(channels=c, lookback=336, horizon=720, batch=1, cpu_threads=1,
                         inference_median_ms=statistics.median(samples), inference_min_ms=min(samples),
                         inference_max_ms=max(samples), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                         total_params=sum(p.numel() for p in model.parameters()),
                         saved_unique_bytes=sum(storages.values()), factors_elements=8*4*16,
                         counterfactual_dense_attention_elements=8*c*c))
    write_rows("stage3_cpu_scaling.csv", rows)


def phase_response(cls):
    rows = []
    for L in (104, 336):
        model = cls(L, 24, 2)
        t = torch.arange(L) * (2 * torch.pi / 24)
        waves = torch.stack([t.cos(), t.sin()]).unsqueeze(1)
        views = model.local_views(waves)
        for j, (width, shift) in enumerate(model.view_specs):
            sv = torch.linalg.svdvals(views[:, 0, j, :])
            rows.append(dict(lookback=L, width=width, shift=shift,
                             phase_singular_min=float(sv.min()), phase_singular_max=float(sv.max())))
    write_rows("stage3_local_phase.csv", rows)


def synthetic(cls):
    # Positive label contains a source interval ending 6 samples before the origin.
    # Negative label depends only on shared phase plus independent noise. Own history
    # contains a noiseless sinusoid in this control so adding peers conveys no extra phase.
    L = 336
    full, zero = cls(L, 24, 2), cls(L, 24, 2, "zero_shift")
    rows = []
    for seed in (37, 71, 109, 163):
        g = torch.Generator().manual_seed(seed)
        n = 1600
        offset = torch.rand(n, 1, generator=g) * (2 * torch.pi)
        t = torch.arange(L).view(1, -1) * (2 * torch.pi / 24)
        phase = (t + offset).sin()
        peer = .5 * phase + torch.randn(n, L, generator=g)
        inputs = torch.stack((phase, peer), dim=1)
        noise = torch.randn(n, generator=g)
        known_lag = peer[:, -10:-6].mean(-1) + .1 * noise
        null = offset[:, 0].sin() + .5 * noise
        own = torch.stack((phase[:, -1], phase[:, -7], torch.ones(n)), dim=-1)
        for mode, model in (("full", full), ("zero_shift", zero)):
            local = model.local_views(inputs)[:, 1].flatten(1)
            features = torch.cat((own, local), -1).double()
            fit, held = features[:1000], features[1000:]
            gram = fit.T @ fit + torch.eye(fit.shape[-1], dtype=fit.dtype)
            for name, y in (("known_source_lag_6", known_lag), ("shared_cycle_independent_noise", null)):
                coef = torch.linalg.solve(gram, fit.T @ y[:1000].double())
                mse = (held @ coef - y[1000:]).square().mean().item()
                rows.append(dict(seed=seed, signal=name, view=mode, ridge=1., fit_windows=1000,
                                 evaluation_windows=600, mse=mse))
    write_rows("stage3_synthetic_lag_probe.csv", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(212021)
    cls = get_cls()
    check_model(cls)
    phase_response(cls)
    synthetic(cls)
    scale(cls)
    print("Verified CPU anchor, isolation, caps, local offsets, synthetic probes and scaling.")
