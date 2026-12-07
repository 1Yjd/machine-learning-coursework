"""Independent trend, short-lived correction, and phase-gated periodic forecasts."""

import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("full", "k32", "energy", "static", "single_scale")
SCALES = (5, 25, 97)
PERIOD_CANDIDATES = (24, 52, 96, 144, 168)
BAND_EDGES = (1 / 48, 1 / 16, 1 / 8, 1 / 4)
EPS = 1e-5


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown spectral variant {variant!r}")
        if lookback < 5 or horizon < 1:
            raise ValueError("Expected at least five history steps and one forecast step")

        self.variant = variant
        self.lookback = lookback
        self.horizon = horizon
        self.half = lookback // 2
        self.widths = tuple(min(width, lookback) for width in SCALES)
        self.local_width = min(24, lookback)

        self.scale_bias = nn.Parameter(torch.tensor([-3.0, -2.0, 1.0]))
        self.scale_activity = nn.Parameter(torch.zeros(len(SCALES)))
        self.trend_damping = nn.Parameter(torch.full((len(SCALES),), -2.0))
        self.local_weights = nn.Parameter(torch.zeros(8, 2))
        self.local_gate = nn.Parameter(torch.tensor([0.0, 1.0]))

        bins = lookback // 2 + 1
        bands = len(BAND_EDGES) + 1
        self.grid_gain = nn.Parameter(torch.zeros(bins, 2))
        self.physical_gain = nn.Parameter(torch.zeros(bins, 2))
        scores = torch.linspace(-0.5, -2.2, bands)
        self.band_bias = nn.Parameter(torch.stack((scores, scores - 0.9)))
        self.band_energy = nn.Parameter(torch.zeros(2, bands))
        self.band_coherence = nn.Parameter(torch.stack((
            torch.full((bands,), 1.0),
            torch.full((bands,), 2.25),
        )))

        t = torch.arange(lookback, dtype=torch.float32)
        lead = 1 + torch.arange(horizon, dtype=torch.float32)
        widths = torch.tensor(self.widths, dtype=torch.float32)
        trend_index = (t[None, :] - widths[:, None] + 1).clamp_min(0)
        self.register_buffer("trend_index", trend_index.long(), persistent=False)
        self.register_buffer("trend_count", t + 1 - trend_index, persistent=False)
        self.register_buffer("trend_tau", (widths / 3).clamp_min(2), persistent=False)

        slope_weights = torch.zeros(lookback, len(SCALES))
        for i, width in enumerate(self.widths):
            slope_t = t[:width] - t[:width].mean()
            slope_weights[-width:, i] = slope_t / slope_t.square().sum()
        self.register_buffer("slope_weights", slope_weights, persistent=False)
        self.register_buffer("lead", lead, persistent=False)
        self.register_buffer("lead_fraction", -torch.expm1(-(lead - 1) / 48), persistent=False)
        local_t = lead / (self.local_width / 2)
        local_leads = torch.stack((torch.exp(-local_t), local_t * torch.exp(-local_t)))
        self.register_buffer("local_leads", local_leads, persistent=False)

        pooling = torch.zeros(self.local_width, 8)
        for i in range(8):
            start = i * self.local_width // 8
            end = max(start + 1, (i + 1) * self.local_width // 8)
            pooling[start:end, i] = 1 / (end - start)
        self.register_buffer("local_pool", pooling, persistent=False)
        self.register_buffer("half_hann", torch.hann_window(self.half, periodic=False), persistent=False)

        frequency = torch.fft.rfftfreq(lookback)
        grid = self._frequency_metadata(frequency)
        for name, tensor in grid.items():
            self.register_buffer(f"grid_{name}", tensor, persistent=False)
        self.register_buffer("grid_future", torch.arange(lookback, lookback + horizon) % lookback,
                             persistent=False)
        self.register_buffer("physical_period", torch.tensor(0))
        for name in (*grid, "future", "history"):
            self.register_buffer(f"physical_{name}", torch.empty(0), persistent=False)
        default_period = 96 if self.half >= 96 else 52 if self.half >= 52 else 0
        self._configure_period(default_period)
        self.register_load_state_dict_post_hook(self._restore_period)

    def _frequency_metadata(self, frequency):
        # Exclude DC. A half-window must contain a complete cycle for its phase
        # signature to enter the gate. The near-limit band is exposed separately.
        band = torch.bucketize(frequency, frequency.new_tensor(BAND_EDGES), right=True)
        resolved = (frequency * self.half >= 1 - 1e-6) & (frequency > 0)
        membership = F.one_hot(band, len(BAND_EDGES) + 1).float() * resolved[:, None]
        phase = -2 * math.pi * frequency.double() * (self.lookback - self.half)
        alignment = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
        # There is no imaginary degree of freedom at the real-FFT endpoints.
        imag_mask = (frequency > 0) & (frequency < 0.5)
        active = frequency > 0
        if self.variant == "k32":
            active = active & (frequency <= min(32 / self.lookback, 0.5) + 1e-7)
        membership = membership * active[:, None]
        return dict(band=band, membership=membership, alignment=alignment,
                    active=active, imag_mask=imag_mask)

    def _configure_period(self, period):
        self._period = period
        self.physical_period.fill_(period)
        if period == 0:
            return
        device = self.physical_period.device
        frequency = torch.fft.rfftfreq(period)
        for name, tensor in self._frequency_metadata(frequency).items():
            setattr(self, f"physical_{name}", tensor.to(device))
        self.physical_future = (torch.arange(self.lookback, self.lookback + self.horizon) % period).to(device)
        self.physical_history = (torch.arange(self.lookback) % period).to(device)

    def _restore_period(self, module, incompatible_keys):
        self._configure_period(int(self.physical_period.item()))

    @torch.no_grad()
    def calibrate(self, series, windows):
        """Choose a calendar period using only the supplied training prefix."""
        series = torch.as_tensor(series, dtype=torch.float32, device="cpu")
        if series.ndim != 2 or len(series) < self.lookback:
            raise ValueError("Expected a complete [training time, channels] prefix")
        if isinstance(windows, int):
            count = min(96, max(24, windows), len(series) - self.lookback + 1)
            starts = torch.linspace(0, len(series) - self.lookback, count).long()
        else:
            starts = torch.as_tensor(windows, dtype=torch.long, device="cpu").flatten() - self.lookback
            if starts.numel() == 0 or starts.min() < 0 or starts.max() + self.lookback > len(series):
                raise ValueError("Calibration origins must keep complete windows inside training")
            starts = starts[torch.linspace(0, len(starts) - 1, min(96, len(starts))).long()]
        channels = torch.linspace(0, series.shape[1] - 1, min(24, series.shape[1])).long()
        time = torch.arange(self.lookback)
        x = series[:, channels][starts[:, None] + time].transpose(1, 2)
        centered_time = (time - time.float().mean()).float()
        x = x - x.mean(dim=-1, keepdim=True)
        x = x - ((x * centered_time).sum(dim=-1, keepdim=True)
                 / centered_time.square().sum()) * centered_time
        early, late = x[..., :self.half], x[..., -self.half:]
        late = late - late.mean(dim=-1, keepdim=True)
        late_power = late.square().mean(dim=-1)
        selected, best = 0, 0.12
        for period in PERIOD_CANDIDATES:
            repeats = self.half // period
            if repeats == 0:
                continue
            template = early[..., -repeats * period:].unflatten(-1, (repeats, period)).mean(dim=-2)
            late_index = (torch.arange(self.half) + self.lookback - self.half - self.half) % period
            prediction = template[..., late_index]
            prediction = prediction - prediction.mean(dim=-1, keepdim=True)
            error = (prediction - late).square().mean(dim=-1)
            skill = (1 - error / late_power.clamp_min(EPS)).clamp(-1, 1)
            score = float(skill[late_power > EPS].mean()) - 0.10 * period / self.half
            if score > best:
                selected, best = period, score
        self._configure_period(selected)

    def _normalize(self, x):
        x = x.transpose(1, 2).float()
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        scale = (centered.square().mean(dim=-1, keepdim=True) + EPS).sqrt()
        return centered / scale, mean, scale

    def _decompose(self, x):
        diffs = x.diff(dim=-1).abs()
        short = diffs[..., -min(12, self.lookback - 1):].mean(dim=-1)
        activity = ((short + EPS).log() - (diffs.mean(dim=-1) + EPS).log()).clamp(-3, 3)
        weights = torch.softmax(self.scale_bias + activity[..., None] * self.scale_activity, dim=-1)
        if self.variant == "single_scale":
            weights = weights * 0 + weights.new_tensor([0, 1, 0])

        accumulated = F.pad(x.cumsum(dim=-1), (1, 0))
        right_sum = accumulated[..., 1:]
        width5 = (right_sum - accumulated[..., self.trend_index[0]]) / self.trend_count[0]
        width25 = (right_sum - accumulated[..., self.trend_index[1]]) / self.trend_count[1]
        width97 = (right_sum - accumulated[..., self.trend_index[2]]) / self.trend_count[2]
        trend = (weights[..., 0, None] * width5 + weights[..., 1, None] * width25
                 + weights[..., 2, None] * width97)
        return x - trend, trend[..., -1:], weights, activity

    def _half_windows(self, residual):
        halves = torch.stack((residual[..., :self.half], residual[..., -self.half:]), dim=-2)
        return (halves - halves.mean(dim=-1, keepdim=True)) * self.half_hann

    def _band_statistics(self, halves, membership, alignment):
        first = halves[..., 0, :]
        last = halves[..., 1, :] * alignment
        cross = first.real * last.real + first.imag * last.imag
        p0 = (first.real.square() + first.imag.square()) @ membership
        p1 = (last.real.square() + last.imag.square()) @ membership
        alignment_power = cross @ membership
        denominator = ((p0 + EPS) * (p1 + EPS)).sqrt()
        coherence = (alignment_power / denominator).clamp(-1, 1)
        # Mark one-sided transients as low energy even when one half has a strong peak.
        common = 2 * p0 * p1 / (p0 + p1 + EPS)
        energy = common / (common.sum(dim=-1, keepdim=True) + EPS)
        return coherence, energy, alignment_power

    def _gate(self, coherence, energy):
        log_energy = torch.log1p(energy[..., None, :] * 10)
        signal = coherence[..., None, :]
        if self.variant == "energy":
            signal = (2 * energy[..., None, :] - 1)
        if self.variant == "static":
            signal = signal * 0
            log_energy = log_energy * 0
        return torch.sigmoid(self.band_bias + self.band_energy * log_energy
                             + self.band_coherence * signal)

    def _apply_filter(self, spectrum, gate, gain, band, active, imag_mask, period, future):
        real = 2 * torch.sigmoid(gain[:, 0])
        imag = gain[:, 1].tanh() * imag_mask
        coefficient = spectrum * torch.complex(real, imag) * active
        tapered = coefficient[..., None, :] * gate[..., band]
        period_values = torch.fft.irfft(tapered, n=period, dim=-1)
        # The two gate knots are lead 1 and the limiting far-lead gate.
        # Reconstruct a period per knot before expanding either along forecast time.
        first = period_values[..., 0, future]
        last = period_values[..., 1, future]
        return torch.lerp(first, last, self.lead_fraction)

    def _physical_pattern(self, residual, half_windows):
        period = self._period
        pad = (-self.lookback) % period
        # The time-0 phase is the same for the grid and the physical template.
        # Compensate for the incomplete final period by counting contributors per phase.
        data = F.pad(residual, (0, pad)).unflatten(-1, (-1, period)).sum(dim=-2)
        counts = self.lookback // period + (self.physical_history[:period] < self.lookback % period)
        pattern = data / counts
        pattern = pattern - pattern.mean(dim=-1, keepdim=True)
        folded_halves = F.pad(half_windows, (0, (-self.half) % period)).unflatten(-1, (-1, period))
        physical_halves = torch.fft.rfft(folded_halves.sum(dim=-2), dim=-1)
        statistics = self._band_statistics(physical_halves, self.physical_membership,
                                           self.physical_alignment)
        return pattern, statistics

    def _spectral(self, residual):
        halves = self._half_windows(residual)
        grid_halves = torch.fft.rfft(halves.contiguous(), n=self.lookback, dim=-1)
        grid = self._band_statistics(grid_halves, self.grid_membership, self.grid_alignment)
        grid_gate = self._gate(grid[0], grid[1])
        remaining, physical = residual, None
        if self._period:
            pattern, physical = self._physical_pattern(residual, halves)
            remaining = residual - pattern[..., self.physical_history]
        grid_spectrum = torch.fft.rfft(remaining.contiguous(), dim=-1)
        spectral = self._apply_filter(grid_spectrum, grid_gate, self.grid_gain, self.grid_band,
                                      self.grid_active, self.grid_imag_mask, self.lookback, self.grid_future)
        if physical is not None:
            physical_gate = self._gate(physical[0], physical[1])
            spectrum = torch.fft.rfft(pattern.contiguous(), dim=-1)
            spectral = spectral + self._apply_filter(
                spectrum, physical_gate, self.physical_gain[:spectrum.shape[-1]],
                self.physical_band, self.physical_active, self.physical_imag_mask,
                self._period, self.physical_future,
            )
        return spectral

    def forward(self, x):
        normalized, mean, scale = self._normalize(x)
        residual, level, weights, activity = self._decompose(normalized)
        slope = normalized @ self.slope_weights
        damped = self.trend_tau[:, None] * -torch.expm1(-self.lead / self.trend_tau[:, None])
        trend = level + (weights * slope * self.trend_damping.sigmoid()) @ damped
        local_features = residual[..., -self.local_width:] @ self.local_pool
        local_gate = torch.sigmoid(self.local_gate[0] + self.local_gate[1] * activity)[..., None]
        local = ((local_features @ self.local_weights) * local_gate) @ self.local_leads
        forecast = trend + self._spectral(residual) + local
        return (forecast * scale + mean).transpose(1, 2)

    @torch.no_grad()
    def diagnostics(self, x):
        normalized, _, _ = self._normalize(x)
        residual, _, weights, activity = self._decompose(normalized)
        halves = self._half_windows(residual)
        spectra = torch.fft.rfft(halves.contiguous(), n=self.lookback, dim=-1)
        coherence, energy, cross = self._band_statistics(spectra, self.grid_membership, self.grid_alignment)
        gate = self._gate(coherence, energy)
        result = {
            "history_activity": activity.mean(dim=1),
            "local_gate": torch.sigmoid(self.local_gate[0] + self.local_gate[1] * activity).mean(dim=1),
            "physical_period": torch.ones_like(activity[:, 0]) * self.physical_period,
        }
        if self._period:
            _, (p_coherence, p_energy, p_cross) = self._physical_pattern(residual, halves)
            p_gate = self._gate(p_coherence, p_energy)
        for band in range(len(BAND_EDGES) + 1):
            result[f"coherence_band_{band}"] = coherence[..., band].mean(dim=1)
            result[f"energy_share_band_{band}"] = energy[..., band].mean(dim=1)
            result[f"alignment_power_band_{band}"] = cross[..., band].mean(dim=1)
            result[f"gate_near_band_{band}"] = gate[..., 0, band].mean(dim=1)
            result[f"gate_far_band_{band}"] = gate[..., 1, band].mean(dim=1)
            if self._period:
                result[f"physical_coherence_band_{band}"] = p_coherence[..., band].mean(dim=1)
                result[f"physical_energy_share_band_{band}"] = p_energy[..., band].mean(dim=1)
                result[f"physical_alignment_power_band_{band}"] = p_cross[..., band].mean(dim=1)
                result[f"physical_gate_far_band_{band}"] = p_gate[..., 1, band].mean(dim=1)
        for scale, width in enumerate(SCALES):
            result[f"trend_weight_{width}"] = weights[..., scale].mean(dim=1)
        return result
