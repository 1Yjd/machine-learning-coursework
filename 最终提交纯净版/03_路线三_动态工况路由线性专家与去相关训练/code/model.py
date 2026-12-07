"""Centered A_bal: affine-equivariant experts with supervised exploration.

Structural FFT/difference losses belong to the shared trainer. No future targets
enter forward, calibration, routing or diagnostics. Expert order: level, phase,
centered multiscale linear. Training-only auxiliary loss matches both loss arms.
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
        if min(self.lookback, self.horizon, self.channels) < 1:
            raise ValueError("lookback, horizon and channels must be positive")
        self.scales = tuple(sorted(set(min(k, self.lookback) for k in (5, 25, 65))))
        self.scale_count = len(self.scales)
        self.seasonal = nn.Linear(self.scale_count * self.lookback, self.horizon, bias=False)
        self.trend = nn.Linear(self.scale_count * self.lookback, self.horizon, bias=False)
        for layer in (self.seasonal, self.trend):
            nn.init.constant_(layer.weight, 1.0 / (self.scale_count * self.lookback))
        self.register_buffer("time_axis", torch.linspace(-1, 1, self.lookback))
        self.register_buffer("short_time_axis", torch.linspace(-1, 1, min(32, self.lookback)))
        for width in self.scales:
            self.register_buffer(f"smooth_stop_{width}", (torch.arange(self.lookback) + width).clamp_max(self.lookback))
            self.register_buffer(f"smooth_repeat_{width}", (width - 1 - torch.arange(self.lookback)).clamp_min(0))
        self.register_buffer("phase_history", torch.zeros(1, self.channels, self.lookback, dtype=torch.long))
        self.register_buffer("phase_future", torch.zeros(1, self.channels, self.horizon, dtype=torch.long))
        self.register_buffer("phase_inverse_counts", torch.zeros(1, self.channels, self.lookback))
        self.register_buffer("phase_valid", torch.zeros(1, self.channels, 1, dtype=torch.bool))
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
        # Dimensionless, sign-invariant statistics preserve affine routing.
        # Exact-zero safeguards avoid scale-dependent epsilon thresholds.
        z = x.transpose(1, 2)
        z = z - z[..., -1:]
        n = self.lookback
        short = z[..., -min(32, n):]
        def safe(v):
            return torch.where(v > 0, v, torch.ones_like(v))
        def ratio(a, b):
            return a / safe(b)
        scale = z.std(-1, unbiased=False)
        ss = short.std(-1, unbiased=False)
        d = z[..., 1:] - z[..., :-1]
        dr = d.square().mean(-1).sqrt() if n > 1 else torch.zeros_like(scale)
        t, ts = self.time_axis.to(x), self.short_time_axis.to(x)
        slope = ((z - z.mean(-1, keepdim=True)) * t).mean(-1) / safe(t.square().mean())
        sls = ((short - short.mean(-1, keepdim=True)) * ts).mean(-1) / safe(ts.square().mean())
        def corr(lag):
            if n <= lag + 1:
                return torch.zeros_like(scale)
            a, b = z[..., lag:], z[..., :-lag]
            a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
            return ratio((a * b).mean(-1), (a.square().mean(-1) * b.square().mean(-1)).sqrt())
        curvature = (d[..., 1:] - d[..., :-1]).square().mean(-1).sqrt() if n > 2 else torch.zeros_like(scale)
        middle = max(1, n // 2)
        early = z[..., :middle].std(-1, unbiased=False)
        late = z[..., -middle:].std(-1, unbiased=False)
        return torch.nan_to_num(torch.stack((ratio(ss, scale).log1p(),
            ratio(slope.abs(), scale), ratio(sls.abs(), scale), ratio(dr, scale),
            corr(1), corr(max(1, min(24, n // 3))),
            ratio((short.mean(-1) - z.mean(-1)).abs(), scale),
            ratio((z[..., -1] - z.mean(-1)).abs(), scale), ratio(curvature, scale),
            ratio(late, early + late).log1p()), -1)).clamp(-20, 20)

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

    def _rebuild_phase_buffers(self):
        # Calibration only: no C x L x H matrix or runtime counts construction.
        period = self.periods.clamp(min=1, max=max(1, self.lookback // 2)).unsqueeze(-1)
        history = torch.arange(self.lookback, device=period.device).unsqueeze(0).remainder(period)
        future = torch.arange(self.lookback, self.lookback + self.horizon, device=period.device).unsqueeze(0).remainder(period)
        counts = self.feature_mean.new_zeros(self.channels, self.lookback)
        counts.scatter_add_(1, history, torch.ones_like(history, dtype=counts.dtype))
        self.phase_history.copy_(history.unsqueeze(0))
        self.phase_future.copy_(future.unsqueeze(0))
        self.phase_inverse_counts.copy_(counts.clamp_min(1).reciprocal().unsqueeze(0))
        self.phase_valid.copy_(((self.periods >= 3) & (self.periods <= self.lookback // 2)).view(1, -1, 1))

    def _periodic_centered(self, centered, anchor):
        sums = torch.zeros_like(centered)
        sums.scatter_add_(2, self.phase_history.expand(centered.shape[0], -1, -1), centered)
        phase = (sums * self.phase_inverse_counts).gather(2, self.phase_future.expand(centered.shape[0], -1, -1))
        gain = 1.0 + 0.25 * self.phase_gain_logits.tanh()
        return anchor + torch.where(self.phase_valid, gain * phase, torch.zeros_like(phase))

    def _periodic(self, x, anchor):
        return self._periodic_centered(x.transpose(1, 2) - anchor[..., :1], anchor)

    def _smooth_weight(self, weight, width):
        # weight @ causal_replicate_average(width), O(HL) interval sums.
        # Column zero receives the left replicate-boundary contributions.
        prefix = F.pad(weight.cumsum(-1), (1, 0))
        stop = getattr(self, f"smooth_stop_{width}")
        smoothed = (prefix.index_select(-1, stop) - prefix[..., :-1]) / width
        extra = (weight * getattr(self, f"smooth_repeat_{width}")).sum(-1, keepdim=True) / width
        return smoothed + F.pad(extra, (0, self.lookback - 1))

    def _effective_weight(self):
        seasonal = self.seasonal.weight.view(self.horizon, self.scale_count, self.lookback)
        trend = self.trend.weight.view(self.horizon, self.scale_count, self.lookback)
        result = seasonal.sum(1)
        for index, width in enumerate(self.scales):
            result = result + self._smooth_weight(trend[:, index] - seasonal[:, index], width)
        return result

    def _dlinear_centered(self, centered, anchor):
        # One input GEMM avoids S-fold B*C intermediates on the C862 setting.
        return anchor + F.linear(centered, self._effective_weight())

    def _dlinear(self, x):
        anchor = self._anchor(x)
        return self._dlinear_centered(x.transpose(1, 2) - anchor[..., :1], anchor)

    def _experts(self, x):
        anchor = self._anchor(x)
        centered = x.transpose(1, 2) - anchor[..., :1]
        return torch.stack((anchor, self._periodic_centered(centered, anchor),
                            self._dlinear_centered(centered, anchor)), 2)

    def components(self, x):
        """Past-only experts [B,C,3,H] and gates [B,C,3]."""
        self._check(x)
        return {"experts": self._experts(x), "gates": self._gates(x)}

    def forward(self, x):
        self._check(x)
        return (self._experts(x) * self._gates(x).unsqueeze(-1)).sum(2).transpose(1, 2)

    def _penalty(self, experts, gates, y):
        # Auxiliary gradients bypass the router. Unsupported periods have no
        # phase parameters in their prediction, and are excluded from phase MSE.
        target = y.transpose(1, 2)
        aux = F.mse_loss(experts[:, :, 2], target)
        valid = self.phase_valid.to(y.dtype)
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
        self._rebuild_phase_buffers()

    def parameter_accounting(self):
        total = sum(p.numel() for p in self.parameters())
        router = sum(p.numel() for p in self.router.parameters())
        inactive = router + 3 if self.variant == "uniform" else router if self.variant == "constant" else 3
        return {"total": total, "active": total - inactive, "inactive_ablation_only": inactive,
                "dlinear": sum(p.numel() for p in self.seasonal.parameters()) + sum(p.numel() for p in self.trend.parameters()),
                "centered_multiscale_linear": self.seasonal.weight.numel() + self.trend.weight.numel(),
                "causal_scales": list(self.scales), "expert_bias_parameters": 0,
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
