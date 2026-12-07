"""CPU-only synthetic contract/gradient/calibration checks; reads no datasets."""
import importlib.util
import json
from pathlib import Path
import torch


def load(path):
    spec = importlib.util.spec_from_file_location(path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def old_periodic_reference(x, periods, horizon):
    """Prior eager loop, kept only as a CPU parity oracle."""
    z = x.transpose(1, 2)
    lookback = x.shape[1]
    anchor = (.5 * z[..., -1:] + .5 * z[..., -min(32, lookback):].mean(-1, keepdim=True)).expand(-1, -1, horizon)
    periodic = anchor.clone()
    for period in periods.unique().tolist():
        if period < 2 or period > lookback // 2:
            continue
        selected = (periods == period).nonzero(as_tuple=True)[0]
        history = z[:, selected]
        phase = torch.arange(lookback) % period
        sums = x.new_zeros(x.shape[0], len(selected), period)
        sums.scatter_add_(2, phase.view(1, 1, -1).expand_as(history), history)
        counts = torch.bincount(phase, minlength=period).to(x.dtype).clamp_min(1)
        future = torch.arange(lookback, lookback + horizon) % period
        periodic[:, selected] = (sums / counts)[..., future]
    return periodic


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    root = Path(__file__).resolve().parents[1]
    checks = []
    for version in ("v1_router", "v2_heterogeneous"):
        Model = load(root / "versions" / version / "model.py")
        for lookback, horizon, channels in ((336, 96, 7), (104, 60, 7), (12, 8, 3), (3, 2, 1)):
            model = Model(lookback, horizon, channels).cpu()
            x = torch.randn(2, lookback, channels)
            model.calibrate(torch.randn(max(2 * lookback, 10), channels), windows=8)
            prediction = model(x)
            penalty = model.training_penalty(x)
            assert prediction.shape == (2, horizon, channels)
            assert torch.isfinite(prediction).all() and torch.isfinite(penalty) and penalty.ndim == 0
            (prediction.square().mean() + penalty).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            assert all(v.shape == (2,) and torch.isfinite(v).all() for v in model.diagnostics(x).values())
            assert torch.allclose(model._gates(x).sum(-1), torch.ones(2, channels), atol=1e-6)
            checks.append({"version": version, "L": lookback, "H": horizon, "C": channels,
                           "parameters": sum(p.numel() for p in model.parameters()), "passed": True})
    Model = load(root / "versions" / "v2_heterogeneous" / "model.py")
    parity = []
    for lookback, horizon, periods in ((336, 720, [0, 24, 48, 168, 7, 24]),
                                       (104, 60, [0, 52, 13, 3, 1, 53]),
                                       (12, 8, [0, 2, 3, 4, 6, 1000])):
        parity_model = Model(lookback, horizon, len(periods))
        parity_model.periods.copy_(torch.tensor(periods))
        parity_x = torch.randn(3, lookback, len(periods))
        reference = old_periodic_reference(parity_x, parity_model.periods, horizon)
        actual = parity_model._templates(parity_x)[:, :, 1]
        assert torch.equal(actual, reference)
        restored = Model(lookback, horizon, len(periods))
        restored.load_state_dict(parity_model.state_dict())
        assert torch.equal(restored._templates(parity_x), parity_model._templates(parity_x))
        assert torch.equal(restored._prior(parity_x), parity_model._prior(parity_x))
        assert torch.equal(restored(parity_x), parity_model(parity_x))
        parity.append({"L": lookback, "H": horizon, "periods": periods,
                       "max_absolute_error": float((actual - reference).abs().max()),
                       "state_dict_forecast_and_prior_equal": True})
    adversarial_model = Model(336, 96, 3)
    adversarial_x = torch.randn(2, 336, 3)
    anchor_before = adversarial_model._experts(adversarial_x)[:, :, 0].detach().clone()
    expected = (.5 * adversarial_x[:, -1] + .5 * adversarial_x[:, -32:].mean(1)).unsqueeze(-1).expand(-1, -1, 96)
    assert torch.allclose(anchor_before, expected)
    with torch.no_grad():
        adversarial_model.base.weight.fill_(1e6)
        adversarial_model.base.bias.fill_(1e6)
        adversarial_model.down.fill_(1e4)
        adversarial_model.up.fill_(1e4)
        adversarial_model.expert_bias.fill_(1e6)
    attacked_experts = adversarial_model._experts(adversarial_x)
    assert torch.equal(attacked_experts[:, :, 0], anchor_before)
    assert (attacked_experts[:, :, 1:].abs().max() > 1e4)
    # Saturate the actual softmax to verify the full forecast path. v2 has no
    # forced non-anchor floor, so this is a literal all-anchor route.
    with torch.no_grad():
        adversarial_model.router[-1].weight.zero_()
        adversarial_model.router[-1].bias.copy_(torch.tensor([1000., -1000., -1000.]))
    assert torch.equal(adversarial_model._gates(adversarial_x)[..., 0], torch.ones(2, 3))
    assert torch.equal(adversarial_model(adversarial_x), anchor_before.transpose(1, 2))
    model = Model(336, 96, 3)
    t = torch.arange(2048).float()
    series = torch.stack((torch.sin(2 * torch.pi * t / 24), torch.sin(2 * torch.pi * t / 48), t * .01), -1)
    model.calibrate(series, windows=32)
    assert model.periods.tolist() == [24, 48, 0]
    predicted = model._templates(series[-336:].unsqueeze(0))[0, :2, 1].T
    future = torch.arange(2048, 2144).float()
    truth = torch.stack((torch.sin(2 * torch.pi * future / 24), torch.sin(2 * torch.pi * future / 48)), -1)
    mse = float((predicted - truth).square().mean())
    assert mse < 1e-7
    print(json.dumps({"device": "cpu", "data": "synthetic_only", "contracts": checks,
                      "estimated_periods": model.periods.tolist(), "phase_fold_mse": mse,
                      "anchor_adversarial_invariance": True,
                      "periodic_vectorization_cpu_parity": parity,
                      "v2_parameter_accounting": model.parameter_accounting()}, indent=2))


if __name__ == "__main__":
    main()
