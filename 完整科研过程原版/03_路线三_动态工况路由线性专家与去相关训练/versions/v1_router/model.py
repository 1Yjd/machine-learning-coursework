"""Channel-wise historical-statistic routing; no future/calendar inputs.

All channels share the router and temporal maps. Each channel gets its own gate.
The experts share a dense map and have separate rank-eight linear corrections.
"""
import math
import torch
from torch import nn


class Model(nn.Module):
    feature_count = 10
    expert_count = 3

    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        self.lookback, self.horizon, self.channels = int(lookback), int(horizon), int(channels)
        self.variant = variant
        self.rank = min(8, self.lookback, self.horizon)
        self.base = nn.Linear(self.lookback, self.horizon)
        nn.init.constant_(self.base.weight, 1.0 / self.lookback)
        nn.init.zeros_(self.base.bias)
        self.down = nn.Parameter(torch.empty(3, self.rank, self.lookback))
        self.up = nn.Parameter(torch.zeros(3, self.horizon, self.rank))
        self.expert_bias = nn.Parameter(torch.zeros(3, self.horizon))
        nn.init.normal_(self.down, std=1.0 / math.sqrt(self.lookback))
        self.router = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.constant_logits = nn.Parameter(torch.zeros(3))
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_std", torch.ones(10))

    def _check(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.channels):
            raise ValueError("expected [batch, lookback, channels]")

    def _features(self, x):
        # B,C,L. Statistics are calculated independently for every channel.
        z = x.transpose(1, 2)
        n = z.shape[-1]
        short = z[..., -min(32, n):]
        scale = z.std(-1, unbiased=False).clamp_min(1e-4)
        ss = short.std(-1, unbiased=False).clamp_min(1e-4)
        d = z[..., 1:] - z[..., :-1]
        dr = d.square().mean(-1).sqrt() if n > 1 else torch.zeros_like(scale)
        t = torch.linspace(-1, 1, n, device=x.device, dtype=x.dtype)
        slope = ((z - z.mean(-1, keepdim=True)) * t).mean(-1) / t.square().mean().clamp_min(1e-4)
        ts = torch.linspace(-1, 1, short.shape[-1], device=x.device, dtype=x.dtype)
        sls = ((short - short.mean(-1, keepdim=True)) * ts).mean(-1) / ts.square().mean().clamp_min(1e-4)
        def corr(lag):
            if n <= lag + 1:
                return torch.zeros_like(scale)
            a, b = z[..., lag:], z[..., :-lag]
            a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
            return (a * b).mean(-1) / (a.square().mean(-1) * b.square().mean(-1)).sqrt().clamp_min(1e-4)
        curvature = (d[..., 1:] - d[..., :-1]).square().mean(-1).sqrt() if n > 2 else torch.zeros_like(scale)
        f = torch.stack((scale.log(), (ss / scale).log(), slope / scale, sls / scale,
                         dr / scale, corr(1), corr(max(1, min(24, n // 3))),
                         (short.mean(-1) - z.mean(-1)) / scale,
                         (z[..., -1] - z.mean(-1)) / scale, curvature / scale), -1)
        return torch.nan_to_num(f).clamp(-20, 20)

    def _gates(self, x):
        f = ((self._features(x) - self.feature_mean) / self.feature_std).clamp(-8, 8)
        if self.variant in ("uniform", "no_router"):
            logits = torch.zeros(*f.shape[:-1], 3, device=x.device, dtype=x.dtype)
        elif self.variant in ("constant", "constant_router"):
            logits = self.constant_logits.expand(*f.shape[:-1], 3)
        else:
            if self.variant == "shuffled_stats" and self.training and f.shape[0] > 1:
                f = f.roll(1, 0)
            logits = self.router(f)
        return 0.97 * logits.softmax(-1) + 0.01

    def _experts(self, x):
        z = x.transpose(1, 2)
        level = z.mean(-1, keepdim=True)
        centered = z - level
        hidden = torch.einsum("bcl,krl->bckr", centered, self.down)
        correction = torch.einsum("bckr,khr->bckh", hidden, self.up) + self.expert_bias
        return (self.base(centered) + level).unsqueeze(2) + correction

    def forward(self, x):
        self._check(x)
        return (self._experts(x) * self._gates(x).unsqueeze(-1)).sum(2).transpose(1, 2)

    @torch.no_grad()
    def calibrate(self, series, windows=128):
        """Fit router feature scaling using TRAIN-ONLY standardized [time,C]."""
        series = torch.as_tensor(series, dtype=torch.float32, device="cpu")
        if series.ndim != 2 or series.shape[1] != self.channels or len(series) < self.lookback:
            raise ValueError("calibrate requires train-only [time,channels], time >= lookback")
        count = min(int(windows), len(series) - self.lookback + 1)
        starts = torch.linspace(0, len(series) - self.lookback, count).long()
        total, squares, n = torch.zeros(10), torch.zeros(10), 0
        for start_batch in starts.split(16):
            xb = torch.stack([series[int(s):int(s) + self.lookback] for s in start_batch])
            f = self._features(xb).reshape(-1, 10)
            total += f.sum(0)
            squares += f.square().sum(0)
            n += len(f)
        mean = total / n
        std = (squares / n - mean.square()).clamp_min(0).sqrt().clamp_min(0.05)
        self.feature_mean.copy_(mean.to(self.feature_mean))
        self.feature_std.copy_(std.to(self.feature_std))

    def training_penalty(self, x):
        return x.new_zeros(())

    @torch.no_grad()
    def diagnostics(self, x):
        gates, experts = self._gates(x), self._experts(x)
        mass = gates.mean(1)
        centered = experts - experts.mean(-1, keepdim=True)
        norm = centered.square().mean(-1).sqrt().clamp_min(1e-6)
        corrs = [(centered[:, :, i] * centered[:, :, j]).mean(-1) / (norm[:, :, i] * norm[:, :, j])
                 for i in range(3) for j in range(i + 1, 3)]
        result = {"gate_entropy": -(gates * gates.clamp_min(1e-8).log()).sum(-1).mean(1),
                  "gate_max_mass": mass.max(-1).values,
                  "expert_diversity": 1 - torch.stack(corrs, -1).mean((1, 2))}
        result.update({f"gate_mass_{k}": mass[:, k] for k in range(3)})
        result.update({f"expert_utilization_{k}": (gates.argmax(-1) == k).float().mean(1) for k in range(3)})
        return result
