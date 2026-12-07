"""Heterogeneous convex experts; train-only period and feature calibration.

Draft for staged validation; no capped residual follows the convex mixture.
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
        # Only periodic/trend experts have learned temporal corrections. The
        # level expert is a literal conservative fallback and has no correction.
        self.down = nn.Parameter(torch.empty(2, self.rank, self.lookback))
        self.up = nn.Parameter(torch.zeros(2, self.horizon, self.rank))
        self.expert_bias = nn.Parameter(torch.zeros(2, self.horizon))
        nn.init.normal_(self.down, std=1.0 / math.sqrt(self.lookback))
        self.router = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.constant_logits = nn.Parameter(torch.zeros(3))
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_std", torch.ones(10))
        self.register_buffer("periods", torch.zeros(self.channels, dtype=torch.long))
        self.register_buffer("period_confidence", torch.zeros(self.channels))
        self.prior_weight = 0.001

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
        # A mandatory non-anchor floor would prevent a conservative fallback.
        # v2 permits an arbitrarily concentrated anchor route.
        return logits.softmax(-1)

    def _templates(self, x):
        z = x.transpose(1, 2)
        recent = z[..., -min(32, self.lookback):]
        anchor = (0.5 * z[..., -1:] + 0.5 * recent.mean(-1, keepdim=True)).expand(-1, -1, self.horizon)
        # Fixed [C,L] phase storage supports different periods without dynamic
        # unique/nonzero operations, Python device reads, or [C,H,L] tensors.
        # Indices derive from the persisted periods buffer on every call, so
        # load_state_dict needs no out-of-band cache rebuilding.
        period = self.periods.clamp(min=1, max=max(1, self.lookback // 2)).unsqueeze(-1)
        history_phase = torch.arange(self.lookback, device=x.device).unsqueeze(0).remainder(period)
        future_phase = torch.arange(self.lookback, self.lookback + self.horizon, device=x.device).unsqueeze(0).remainder(period)
        sums = x.new_zeros(x.shape[0], self.channels, self.lookback)
        sums.scatter_add_(2, history_phase.unsqueeze(0).expand(x.shape[0], -1, -1), z)
        counts = x.new_zeros(self.channels, self.lookback)
        counts.scatter_add_(1, history_phase, torch.ones_like(history_phase, dtype=x.dtype))
        values = (sums / counts.clamp_min(1)).gather(2, future_phase.unsqueeze(0).expand(x.shape[0], -1, -1))
        valid_period = ((self.periods >= 2) & (self.periods <= self.lookback // 2)).view(1, -1, 1)
        periodic = torch.where(valid_period, values, anchor)
        forecasts = []
        for length in sorted(set(min(self.lookback, k) for k in (8, 32, 96))):
            tail = z[..., -length:]
            tc = torch.arange(length, device=x.device, dtype=x.dtype) - (length - 1) / 2
            slope = ((tail - tail.mean(-1, keepdim=True)) * tc).sum(-1, keepdim=True) / tc.square().sum().clamp_min(1)
            endpoint = tail.mean(-1, keepdim=True) + slope * (length - 1) / 2
            h = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype)
            tau = float(max(2, length))
            forecasts.append(endpoint + slope * tau * (1 - torch.exp(-h / tau)))
        trend = torch.stack(forecasts, 2).mean(2)
        return torch.stack((anchor, periodic, trend), 2)

    def _experts(self, x):
        z = x.transpose(1, 2)
        level = z.mean(-1, keepdim=True)
        centered = z - level
        hidden = torch.einsum("bcl,krl->bckr", centered, self.down)
        correction = torch.einsum("bckr,khr->bckh", hidden, self.up) + self.expert_bias
        templates = self._templates(x)
        expressive = templates[:, :, 1:] + self.base(centered).unsqueeze(2) + correction
        return torch.cat((templates[:, :, :1], expressive), dim=2)

    def parameter_accounting(self):
        """Count parameters that participate in the selected variant's output."""
        total = sum(p.numel() for p in self.parameters())
        router = sum(p.numel() for p in self.router.parameters())
        constant = self.constant_logits.numel()
        if self.variant in ("uniform", "no_router"):
            inactive = router + constant
        elif self.variant in ("constant", "constant_router"):
            inactive = router
        else:
            inactive = constant
        return {"total": total, "active": total - inactive,
                "inactive_ablation_only": inactive, "anchor_parameters": 0,
                "shared_periodic_trend_dense": sum(p.numel() for p in self.base.parameters()),
                "periodic_trend_low_rank_and_bias": self.down.numel() + self.up.numel() + self.expert_bias.numel(),
                "router": router, "constant_gate_ablation": constant}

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
        nfft = 4 * self.lookback
        power = torch.zeros(self.channels, nfft // 2 + 1)
        t = torch.linspace(-1, 1, self.lookback)
        taper = torch.hann_window(self.lookback, periodic=False)
        for start_batch in starts.split(8):
            xb = torch.stack([series[int(s):int(s) + self.lookback] for s in start_batch]).transpose(1, 2)
            xb = xb - xb.mean(-1, keepdim=True)
            slope = (xb * t).mean(-1, keepdim=True) / t.square().mean().clamp_min(1e-4)
            xb = (xb - slope * t) * taper
            power += torch.fft.rfft(xb, n=nfft, dim=-1).abs().square().sum(0)
        candidates = power.clone()
        candidates[:, :8] = 0
        candidates[:, nfft // 3 + 1:] = 0
        peak = candidates.argmax(-1)
        selected_period = (float(nfft) / peak.clamp_min(1)).round().long()
        band_power = torch.zeros(self.channels)
        for delta in range(-4, 5):
            band_power += power.gather(1, (peak + delta).clamp(0, power.shape[1] - 1).unsqueeze(1)).squeeze(1)
        confidence = band_power / power[:, 1:].sum(-1).clamp_min(1e-8)
        valid = (confidence >= 0.35) & (selected_period >= 3) & (selected_period <= self.lookback // 2)
        self.periods.copy_(torch.where(valid, selected_period, torch.zeros_like(selected_period)).to(self.periods))
        self.period_confidence.copy_(torch.where(valid, confidence, torch.zeros_like(confidence)).to(self.period_confidence))

    def training_penalty(self, x):
        if self.variant in ("no_prior", "uniform", "no_router", "constant", "constant_router"):
            return x.new_zeros(())
        pi, q = self._gates(x), self._prior(x).detach()
        return self.prior_weight * (q * (q.clamp_min(1e-6).log() - pi.clamp_min(1e-6).log())).sum(-1).mean()

    def _prior(self, x):
        f = self._features(x)
        standardized = ((f - self.feature_mean) / self.feature_std).clamp(-4, 4)
        anchor = 0.5 * standardized[..., 4] - 0.25 * standardized[..., 2].abs()
        trend = 0.5 * standardized[..., 2].abs() - 0.25 * standardized[..., 9]
        z = x.transpose(1, 2)
        lag = self.periods.clamp(min=1, max=max(1, self.lookback - 1))
        index = (torch.arange(self.lookback, device=x.device).view(1, 1, -1) - lag.view(1, -1, 1)).clamp_min(0)
        shifted = z.gather(-1, index.expand(x.shape[0], -1, -1))
        valid = torch.arange(self.lookback, device=x.device).view(1, 1, -1) >= lag.view(1, -1, 1)
        count = valid.sum(-1).clamp_min(1)
        ma, mb = (z * valid).sum(-1) / count, (shifted * valid).sum(-1) / count
        a, b = (z - ma.unsqueeze(-1)) * valid, (shifted - mb.unsqueeze(-1)) * valid
        ac = (a * b).sum(-1) / (a.square().sum(-1) * b.square().sum(-1)).sqrt().clamp_min(1e-5)
        cyc = 2 * self.period_confidence * ac.clamp_min(0) - 0.5
        return torch.stack((anchor, cyc, trend), -1).softmax(-1)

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
