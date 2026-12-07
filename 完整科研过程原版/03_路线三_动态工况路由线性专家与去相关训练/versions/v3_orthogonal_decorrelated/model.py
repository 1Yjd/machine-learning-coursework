"""A_bal: fixed level/phase experts and full DLinear, with supervised exploration.

Structural FFT/difference losses belong to the shared trainer. No future targets
enter forward, calibration, routing or diagnostics. Expert order: level, phase,
DLinear. The training-only auxiliary loss is identical in both loss arms.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    feature_count, expert_count = 10, 3

    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in ("full", "uniform", "constant", "shuffled_stats"):
            raise ValueError("unknown routing variant")
        self.lookback, self.horizon, self.channels = int(lookback), int(horizon), int(channels)
        self.variant = variant
        self.seasonal = nn.Linear(self.lookback, self.horizon)
        self.trend = nn.Linear(self.lookback, self.horizon)
        for layer in (self.seasonal, self.trend):
            nn.init.constant_(layer.weight, 1.0 / self.lookback)
            nn.init.zeros_(layer.bias)
        self.router = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.constant_logits = nn.Parameter(torch.zeros(3))
        self.phase_gain_logits = nn.Parameter(torch.zeros(self.horizon))
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_std", torch.ones(10))
        self.register_buffer("periods", torch.zeros(self.channels, dtype=torch.long))
        self.register_buffer("period_confidence", torch.zeros(self.channels))
        self.auxiliary_weight, self.entropy_weight = 0.1, 0.001

    def _check(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.channels):
            raise ValueError("expected [batch, lookback, channels]")

    def _features(self, x):
        z = x.transpose(1, 2)
        n = self.lookback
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
        return torch.nan_to_num(torch.stack((scale.log(), (ss / scale).log(), slope / scale,
            sls / scale, dr / scale, corr(1), corr(max(1, min(24, n // 3))),
            (short.mean(-1) - z.mean(-1)) / scale,
            (z[..., -1] - z.mean(-1)) / scale, curvature / scale), -1)).clamp(-20, 20)

    def _routing_features(self, x):
        # This deterministic intervention is used during training AND inference.
        # It never couples different windows/batches, so batch size cannot change it.
        if self.variant == "shuffled_stats":
            x = x.roll(1, 2) if self.channels > 1 else x.roll(max(1, self.lookback // 2), 1)
        return self._features(x)

    def _gates(self, x):
        if self.variant == "uniform":
            return x.new_full((x.shape[0], self.channels, 3), 1.0 / 3)
        if self.variant == "constant":
            return self.constant_logits.softmax(-1).expand(x.shape[0], self.channels, -1)
        f = ((self._routing_features(x) - self.feature_mean) / self.feature_std).clamp(-8, 8)
        return self.router(f).softmax(-1)

    def _anchor(self, x):
        z = x.transpose(1, 2)
        return (0.5 * z[..., -1:] + 0.5 * z[..., -min(32, self.lookback):].mean(-1, keepdim=True)).expand(-1, -1, self.horizon)

    def _periodic(self, x, anchor):
        z = x.transpose(1, 2)
        period = self.periods.clamp(min=1, max=max(1, self.lookback // 2)).unsqueeze(-1)
        history = torch.arange(self.lookback, device=x.device).unsqueeze(0).remainder(period)
        future = torch.arange(self.lookback, self.lookback + self.horizon, device=x.device).unsqueeze(0).remainder(period)
        sums = x.new_zeros(x.shape[0], self.channels, self.lookback)
        sums.scatter_add_(2, history.unsqueeze(0).expand(x.shape[0], -1, -1), z)
        counts = x.new_zeros(self.channels, self.lookback)
        counts.scatter_add_(1, history, torch.ones_like(history, dtype=x.dtype))
        phase = (sums / counts.clamp_min(1)).gather(2, future.unsqueeze(0).expand(x.shape[0], -1, -1))
        valid = ((self.periods >= 3) & (self.periods <= self.lookback // 2)).view(1, -1, 1)
        # Bounded gain preserves the phase template while admitting calibration.
        gain = 1.0 + 0.25 * self.phase_gain_logits.tanh()
        return torch.where(valid, anchor + gain * (phase - anchor), anchor)

    def _dlinear(self, x):
        z = x.transpose(1, 2)
        # Canonical DLinear decomposition: replicate-padded 25-point average.
        trend = F.avg_pool1d(F.pad(z, (12, 12), mode="replicate"), 25, stride=1)
        return self.seasonal(z - trend) + self.trend(trend)

    def _experts(self, x):
        anchor = self._anchor(x)
        return torch.stack((anchor, self._periodic(x, anchor), self._dlinear(x)), 2)

    def forward(self, x):
        self._check(x)
        return (self._experts(x) * self._gates(x).unsqueeze(-1)).sum(2).transpose(1, 2)

    def _penalty(self, experts, gates, y):
        # Auxiliary gradients bypass the router. Unsupported periods have no
        # phase parameters in their prediction, and are excluded from phase MSE.
        target = y.transpose(1, 2)
        aux = F.mse_loss(experts[:, :, 2], target)
        valid = ((self.periods >= 3) & (self.periods <= self.lookback // 2)).to(y.dtype).view(1, -1, 1)
        phase_aux = ((experts[:, :, 1] - target).square() * valid).sum()
        phase_aux = phase_aux / (valid.sum().clamp_min(1) * y.shape[0] * self.horizon)
        entropy = -(gates * gates.clamp_min(1e-8).log()).sum(-1).mean()
        return self.auxiliary_weight * (aux + phase_aux) - self.entropy_weight * entropy

    def training_step(self, x, y):
        """Shared-trainer fast path; compute forecasts and features only once."""
        self._check(x)
        experts, gates = self._experts(x), self._gates(x)
        pred = (experts * gates.unsqueeze(-1)).sum(2).transpose(1, 2)
        return pred, self._penalty(experts, gates, y)

    def training_penalty(self, x, y):
        return self._penalty(self._experts(x), self._gates(x), y)

    @torch.no_grad()
    def calibrate(self, series, windows=128):
        """Accept TRAIN-ONLY standardized [time,C]; all fitting runs on CPU."""
        series = torch.as_tensor(series, dtype=torch.float32, device="cpu")
        if series.ndim != 2 or series.shape[1] != self.channels or len(series) < self.lookback:
            raise ValueError("train-only [time,channels] must contain a full lookback")
        count = min(max(1, int(windows)), len(series) - self.lookback + 1)
        starts = torch.linspace(0, len(series) - self.lookback, count).long()
        total, squares, n = torch.zeros(10), torch.zeros(10), 0
        nfft = 4 * self.lookback
        power = torch.zeros(self.channels, nfft // 2 + 1)
        t = torch.linspace(-1, 1, self.lookback)
        taper = torch.hann_window(self.lookback, periodic=False)
        for sb in starts.split(8):
            xb = torch.stack([series[int(s):int(s) + self.lookback] for s in sb])
            f = self._routing_features(xb).reshape(-1, 10)
            total += f.sum(0)
            squares += f.square().sum(0)
            n += len(f)
            z = xb.transpose(1, 2)
            z = z - z.mean(-1, keepdim=True)
            slope = (z * t).mean(-1, keepdim=True) / t.square().mean().clamp_min(1e-4)
            power += torch.fft.rfft((z - slope * t) * taper, n=nfft, dim=-1).abs().square().sum(0)
        mean = total / n
        std = (squares / n - mean.square()).clamp_min(0).sqrt().clamp_min(0.05)
        self.feature_mean.copy_(mean.to(self.feature_mean))
        self.feature_std.copy_(std.to(self.feature_std))
        candidates = power.clone()
        candidates[:, :8] = 0
        candidates[:, nfft // 3 + 1:] = 0
        peak = candidates.argmax(-1)
        periods = (float(nfft) / peak.clamp_min(1)).round().long()
        band = torch.zeros(self.channels)
        for delta in range(-4, 5):
            band += power.gather(1, (peak + delta).clamp(0, power.shape[1] - 1).unsqueeze(1)).squeeze(1)
        confidence = band / power[:, 1:].sum(-1).clamp_min(1e-8)
        valid = (confidence >= 0.35) & (periods >= 3) & (periods <= self.lookback // 2)
        self.periods.copy_(torch.where(valid, periods, torch.zeros_like(periods)).to(self.periods))
        self.period_confidence.copy_(torch.where(valid, confidence, torch.zeros_like(confidence)).to(self.period_confidence))

    def parameter_accounting(self):
        total = sum(p.numel() for p in self.parameters())
        router = sum(p.numel() for p in self.router.parameters())
        inactive = router + 3 if self.variant == "uniform" else router if self.variant == "constant" else 3
        return {"total": total, "active": total - inactive, "inactive_ablation_only": inactive,
                "dlinear": sum(p.numel() for p in self.seasonal.parameters()) + sum(p.numel() for p in self.trend.parameters()),
                "router": router, "anchor_parameters": 0, "phase_parameters": self.phase_gain_logits.numel()}

    @torch.no_grad()
    def diagnostics(self, x):
        gates, experts = self._gates(x), self._experts(x)
        mass = gates.mean(1)
        out = {"gate_entropy": -(gates * gates.clamp_min(1e-8).log()).sum(-1).mean(1),
               "gate_max_mass": mass.max(-1).values,
               "channel_gate_max": gates.max(-1).values.mean(1),
               "gate_mass_channel_std": gates.std(1, unbiased=False).mean(-1)}
        out.update({f"gate_mass_{k}": mass[:, k] for k in range(3)})
        out.update({f"expert_utilization_{k}": (gates.argmax(-1) == k).float().mean(1) for k in range(3)})
        scale = x.std(1, unbiased=False).clamp_min(1e-4)
        distances = [(experts[:, :, i] - experts[:, :, j]).square().mean(-1).sqrt() / scale
                     for i in range(3) for j in range(i + 1, 3)]
        out["expert_pair_rms"] = torch.stack(distances, -1).mean((1, 2))
        a, b = experts[:, :, 1], experts[:, :, 2]
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        den = (a.square().mean(-1) * b.square().mean(-1)).sqrt()
        valid = den > 1e-8
        corr = (a * b).mean(-1) / den.clamp_min(1e-8)
        out["phase_dlinear_correlation"] = (corr * valid).sum(1) / valid.sum(1).clamp_min(1)
        out["phase_dlinear_correlation_valid_fraction"] = valid.float().mean(1)
        return out
