"""CPU-only synthetic checks; reads no benchmark data, labels or run results."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("route3_v4", root / "versions/v4_centered_regime_experts/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = []

    # Every inherited runner route, including realistic large channel count.
    for L, H, C, variants in [(96, 48, 3, ("full", "uniform", "constant", "shuffled_stats")),
                              (1, 2, 1, ("full",)), (104, 60, 7, ("full",)),
                              (336, 96, 862, ("full",))]:
        for variant in variants:
            model = module.Model(L, H, C, variant)
            model.calibrate(torch.randn(L + 20, C), windows=4)
            x, y = torch.randn(2, L, C), torch.randn(2, H, C)
            # Nontrivial router and expert weights make invariance informative.
            with torch.no_grad():
                model.router[-1].weight.normal_(std=.1)
                model.seasonal.weight.add_(torch.randn_like(model.seasonal.weight) * .01)
                model.trend.weight.add_(torch.randn_like(model.trend.weight) * .01)
                model.phase_gain_logits.normal_()
            pred, penalty = model.training_step(x, y)
            assert pred.shape == y.shape and penalty.ndim == 0
            assert torch.equal(pred, model(x))
            assert torch.equal(penalty, model.training_penalty(x, y))
            ((pred - y).square().mean() + penalty).backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            assert all(v.shape == (2,) and torch.isfinite(v).all() for v in model.diagnostics(x).values())
            clone = module.Model(L, H, C, variant)
            clone.load_state_dict(model.state_dict())
            assert torch.equal(pred, clone(x))
            assert torch.allclose(model(x[:1]), pred[:1], atol=3e-6, rtol=3e-6)
            scale = torch.linspace(-2.5, 3.5, C).view(1, 1, C)
            scale = torch.where(scale.abs() < .2, torch.full_like(scale, .8), scale)
            shift = torch.linspace(-4., 4., C).view(1, 1, C)
            changed = scale * x + shift
            translated = model(x + shift)
            assert torch.allclose(translated, pred + shift, atol=1e-5, rtol=1e-5)
            assert torch.allclose(model(changed), scale * pred + shift, atol=2e-5, rtol=2e-5)
            assert torch.allclose(model._gates(changed), model._gates(x), atol=2e-5, rtol=2e-5)
            # Constant windows must stay exact constant even after training.
            constant = torch.full_like(x, 3.)
            assert torch.allclose(model(constant), torch.full_like(y, 3.), atol=1e-6)
            parts = model.components(x)
            assert parts["experts"].shape == (2, C, 3, H)
            assert parts["gates"].shape == (2, C, 3)
            records.append({"shape": [L, H, C], "variant": variant,
                            "parameters": model.parameter_accounting()})

    # Independent reference: explicit causal pooling and six dense projections.
    model = module.Model(19, 11, 3).double()
    reference = copy.deepcopy(model)
    for p in (model.seasonal.weight, model.trend.weight):
        with torch.no_grad():
            p.normal_(std=.1)
    reference.load_state_dict(model.state_dict())
    x = torch.randn(2, 19, 3, dtype=torch.float64)
    anchor = reference._anchor(x)
    centered = x.transpose(1, 2) - anchor[..., :1]
    expected = anchor.clone()
    for i, width in enumerate(reference.scales):
        trend = F.avg_pool1d(F.pad(centered, (width - 1, 0), mode="replicate"), width, stride=1)
        ws = reference.seasonal.weight[:, i * 19:(i + 1) * 19]
        wt = reference.trend.weight[:, i * 19:(i + 1) * 19]
        expected = expected + F.linear(centered - trend, ws) + F.linear(trend, wt)
    actual = model._dlinear(x)
    assert torch.allclose(actual, expected, atol=2e-14, rtol=2e-14)
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    assert torch.allclose(model.seasonal.weight.grad, reference.seasonal.weight.grad, atol=2e-13, rtol=2e-13)
    assert torch.allclose(model.trend.weight.grad, reference.trend.weight.grad, atol=2e-13, rtol=2e-13)

    # Synthetic phase support, unsupported fallback, and starvation protection.
    L, H, C = 96, 48, 3
    t = torch.arange(5 * L).float()
    train = torch.stack((torch.sin(2 * torch.pi * t / 12), torch.sin(2 * torch.pi * t / 24), t / L), 1)
    model = module.Model(L, H, C)
    model.calibrate(train, windows=16)
    assert model.periods.tolist() == [12, 24, 0], model.periods
    x = train[:L].unsqueeze(0).repeat(2, 1, 1)
    truth = train[L:L + H].unsqueeze(0).repeat(2, 1, 1)
    anchor = model._anchor(x).clone()
    phase = model._experts(x)[:, :, 1]
    assert (phase[:, :2] - truth.transpose(1, 2)[:, :2]).square().mean() < 1e-8
    assert torch.equal(phase[:, 2], anchor[:, 2])
    with torch.no_grad():
        model.router[-1].weight.zero_()
        model.router[-1].bias.copy_(torch.tensor([1000., -1000., -1000.]))
    assert torch.equal(model(x), anchor.transpose(1, 2))
    y = 1.7 * truth + .3
    (model(x) - y).square().mean().backward()
    prefixes = ("seasonal", "trend", "phase_gain")
    main_grad = {name: p.grad.norm().item() for name, p in model.named_parameters() if name.startswith(prefixes)}
    assert all(v == 0 for v in main_grad.values())
    model.zero_grad(set_to_none=True)
    pred, penalty = model.training_step(x, y)
    ((pred - y).square().mean() + penalty).backward()
    aux_grad = {name: p.grad.norm().item() for name, p in model.named_parameters() if name.startswith(prefixes)}
    assert all(v > 0 for v in aux_grad.values()), aux_grad
    with torch.no_grad():
        model.seasonal.weight.fill_(1e6)
        model.trend.weight.fill_(-1e6)
        model.phase_gain_logits.fill_(1e6)
    assert torch.equal(model._experts(x)[:, :, 0], anchor)
    assert torch.equal(model(x), anchor.transpose(1, 2))

    result = {"scope": "CPU synthetic engineering checks; no real dataset or benchmark labels",
              "torch": torch.__version__, "device": "cpu", "shapes_variants": records,
              "calibrated_periods": model.periods.tolist(), "main_starved_gradients": main_grad,
              "auxiliary_gradients": aux_grad,
              "checks": ["runner interfaces and diagnostics", "finite gradients", "state roundtrip",
                         "batch independence", "per-channel signed affine equivariance",
                         "router affine invariance", "constant preservation", "explicit causal forward/gradient equivalence",
                         "phase alignment", "unsupported fallback", "exact pure anchor", "auxiliary starvation protection"],
              "not_verified": ["CUDA Graph execution", "GPU memory or speed", "forecast accuracy"]}
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
