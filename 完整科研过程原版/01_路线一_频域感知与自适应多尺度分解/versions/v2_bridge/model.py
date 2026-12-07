"""A history-only endpoint bridge and gated local extrapolator."""

import importlib.util
import math
from pathlib import Path

import torch
from torch import nn


# The shared runner loads each version directly from its source file.
V1_PATH = Path(__file__).resolve().parents[1] / "v1_spectral" / "model.py"
_v1_spec = importlib.util.spec_from_file_location("route1_v1_spectral", V1_PATH)
_v1 = importlib.util.module_from_spec(_v1_spec)
_v1_spec.loader.exec_module(_v1)


EPS = 1e-12
TAIL_BINS = 8


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in ("full", "no_bridge", "no_tail"):
            raise ValueError(f"Unknown v2 variant {variant!r}")
        if lookback < 4:
            raise ValueError("v2 requires at least four history samples")

        self.variant = variant
        self.spectral = _v1.SpectralInterpolation(lookback, horizon)
        self.tail_length = min(48, max(2, lookback // 4))
        self.activity_length = min(12, lookback - 2)
        self.gate_weight = nn.Parameter(torch.zeros(5))
        self.gate_bias = nn.Parameter(torch.tensor(math.log(9.0)))

        r = self.tail_length
        t = torch.arange(lookback, dtype=torch.float32)
        bridge = ((t - (lookback - r)) / (r - 1)).clamp(0, 1)
        diff_bins = torch.fft.rfftfreq(r) > 1 / 8
        high_mask = diff_bins[1:]
        tail_time = torch.arange(r, dtype=torch.float32)
        centered_time = tail_time - tail_time.mean()
        self.register_buffer("bridge", bridge, persistent=False)
        self.register_buffer("hann", torch.hann_window(r, periodic=False), persistent=False)
        self.register_buffer("high_mask", high_mask, persistent=False)
        self.register_buffer(
            "slope_weights", centered_time / centered_time.square().sum(), persistent=False
        )

        if variant != "no_tail":
            self.tail_coefficients = nn.Parameter(torch.zeros(2, TAIL_BINS))
            pooling = torch.zeros(r, TAIL_BINS)
            for index in range(TAIL_BINS):
                start = index * r // TAIL_BINS
                end = max(start + 1, (index + 1) * r // TAIL_BINS)
                pooling[start:end, index] = 1 / (end - start)
            lead = torch.arange(horizon, dtype=torch.float32)
            decay = torch.exp(-lead / (r / 2))
            lead_weights = torch.stack((decay, decay * lead / r))
            self.register_buffer("pooling", pooling, persistent=False)
            self.register_buffer("lead_weights", lead_weights, persistent=False)

    @staticmethod
    def _log_ratio(numerator, denominator):
        return (numerator + EPS).log() - (denominator + EPS).log()

    def _gate(self, x, tail, delta):
        differences = x.diff(dim=-1)
        endpoint_activity = differences[..., -self.activity_length :].abs().mean(dim=-1)
        past_activity = differences[..., : -self.activity_length].abs().mean(dim=-1)
        activity = self._log_ratio(endpoint_activity, past_activity)

        tail_diff_count = self.tail_length - 1
        endpoint_energy = differences[..., -tail_diff_count :].square().mean(dim=-1)
        past_energy = differences[..., : -tail_diff_count].square().mean(dim=-1)
        energy_ratio = self._log_ratio(endpoint_energy, past_energy)

        windowed = (tail - tail.mean(dim=-1, keepdim=True)) * self.hann
        spectrum = torch.fft.rfft(windowed, dim=-1)[..., 1:]
        power = spectrum.abs().square()
        high = (power * self.high_mask).sum(dim=-1)
        low = (power * (~self.high_mask)).sum(dim=-1)
        spectral_ratio = self._log_ratio(high, low)
        slope = (tail * self.slope_weights).sum(dim=-1)
        features = torch.stack((activity, energy_ratio, spectral_ratio, delta.abs(), slope), dim=-1)
        gate = torch.sigmoid(features @ self.gate_weight + self.gate_bias).unsqueeze(-1)
        return gate, activity

    def forward(self, x):
        normalized, mean, scale = _v1.normalize(x.transpose(1, 2))
        tail = normalized[..., -self.tail_length :]
        delta = normalized[..., -1] - normalized[..., 0]
        gate, _ = self._gate(normalized, tail, delta)

        if self.variant != "no_bridge":
            normalized = normalized - delta.unsqueeze(-1) * self.bridge
        forecast = gate * self.spectral(normalized)

        if self.variant != "no_tail":
            levels = tail @ self.pooling
            coefficients = levels @ self.tail_coefficients.T
            forecast = forecast + (1 - gate) * (coefficients @ self.lead_weights)

        return (forecast * scale + mean).transpose(1, 2)

    def diagnostics(self, x):
        normalized, _, _ = _v1.normalize(x.transpose(1, 2))
        tail = normalized[..., -self.tail_length :]
        delta = normalized[..., -1] - normalized[..., 0]
        gate, activity = self._gate(normalized, tail, delta)
        gate = gate.squeeze(-1)
        return {
            "gate": gate.mean(dim=1),
            "gate_second_moment": gate.square().mean(dim=1),
            "J": activity.mean(dim=1),
            "J_second_moment": activity.square().mean(dim=1),
            "gate_J_cross_moment": (gate * activity).mean(dim=1),
        }
