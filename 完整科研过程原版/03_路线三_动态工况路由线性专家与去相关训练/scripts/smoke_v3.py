"""CPU synthetic engineering checks. No benchmark or test files are read."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import torch

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run with CUDA_VISIBLE_DEVICES=''"
torch.set_num_threads(2)
root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("route3_v3", root / "versions/v3_orthogonal_decorrelated/model.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.manual_seed(2021)
records = []
for L, H, C in [(336, 96, 7), (104, 60, 7), (12, 8, 3), (3, 2, 1)]:
    for variant in ("full", "uniform", "constant", "shuffled_stats"):
        model = module.Model(L, H, C, variant)
        model.calibrate(torch.randn(L + 40, C), windows=8)
        x, y = torch.randn(2, L, C), torch.randn(2, H, C)
        pred, penalty = model.training_step(x, y)
        assert pred.shape == y.shape and penalty.ndim == 0
        assert torch.isfinite(pred).all() and torch.isfinite(penalty)
        assert torch.equal(pred, model(x))
        assert torch.equal(penalty, model.training_penalty(x, y))
        loss = (pred - y).square().mean() + penalty
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert all(v.shape == (2,) and torch.isfinite(v).all() for v in model.diagnostics(x).values())
        clone = module.Model(L, H, C, variant)
        clone.load_state_dict(model.state_dict())
        assert torch.equal(pred, clone(x))
        assert torch.allclose(model(x[:1]), pred[:1], atol=2e-6)
        records.append({"shape": [L, H, C], "variant": variant,
                        "parameters": model.parameter_accounting(), "loss": loss.item()})

L, H, C = 96, 48, 3
t = torch.arange(5 * L).float()
train = torch.stack((torch.sin(2 * torch.pi * t / 12), torch.sin(2 * torch.pi * t / 24), t / L), 1)
model = module.Model(L, H, C)
model.calibrate(train, windows=16)
assert model.periods.tolist() == [12, 24, 0], model.periods
x = train[:L].unsqueeze(0).repeat(2, 1, 1)
truth = train[L:L+H].unsqueeze(0).repeat(2, 1, 1)
anchor = model._anchor(x).clone()
phase = model._experts(x)[:, :, 1]
assert torch.mean((phase[:, :2] - truth.transpose(1, 2)[:, :2]) ** 2) < 1e-8
assert torch.equal(phase[:, 2], anchor[:, 2])
with torch.no_grad():
    model.router[-1].weight.zero_()
    model.router[-1].bias.copy_(torch.tensor([1000., -1000., -1000.]))
assert torch.equal(model(x), anchor.transpose(1, 2)), "pure anchor must be reachable"
# Deliberately starve both trainable experts in the MAIN task objective.
y = 1.7 * truth + 0.3
pred = model(x)
((pred - y) ** 2).mean().backward()
main_grad = {name: p.grad.norm().item() for name, p in model.named_parameters()
             if name.startswith(("seasonal", "trend", "phase_gain"))}
assert all(value == 0 for value in main_grad.values())
model.zero_grad(set_to_none=True)
pred, penalty = model.training_step(x, y)
(((pred - y) ** 2).mean() + penalty).backward()
aux_grad = {name: p.grad.norm().item() for name, p in model.named_parameters()
            if name.startswith(("seasonal", "trend", "phase_gain"))}
assert all(value > 0 for value in aux_grad.values()), aux_grad
with torch.no_grad():
    model.seasonal.weight.fill_(1e6)
    model.trend.bias.fill_(1e6)
    model.phase_gain_logits.fill_(1e6)
assert torch.equal(model._experts(x)[:, :, 0], anchor)
assert torch.equal(model(x), anchor.transpose(1, 2))
# The ablation's donor statistics do not depend on other samples or batch size.
shuffled = module.Model(L, H, C, "shuffled_stats")
with torch.no_grad():
    shuffled.router[-1].weight.normal_()
assert torch.allclose(shuffled(x[:1]), shuffled(torch.cat((x[:1], torch.randn_like(x[:1]))))[:1], atol=2e-6)
output = {"scope": "CPU synthetic engineering only; no real datasets, validation or test labels",
          "torch": torch.__version__, "shapes_variants": records,
          "calibrated_periods": model.periods.tolist(),
          "starved_main_gradient_norms": main_grad,
          "auxiliary_gradient_norms": aux_grad,
          "checks": "finite forward/backward; fast-path equivalence; serialization; batch independence; phase alignment; unsupported fallback; exact pure-anchor and anchor isolation"}
print(json.dumps(output, ensure_ascii=False, indent=2))
