"""Level-anchored temporal forecast and frozen full-band v3 forecast."""

import math
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SCALES = (5, 25, 97)
CROSS_LAGS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233)
VARIANTS = ("full", "temporal_only", "spectral_only", "single_scale", "no_cross_lag")
EPS = 1e-5


@lru_cache(maxsize=1)
def _spectral_class():
    path = Path(__file__).resolve().parents[1] / "v3_coherence_decomp" / "model.py"
    spec = spec_from_file_location("route1_stage3_spectral", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown v4 variant {variant!r}")
        if lookback < 5 or horizon < 1 or channels < 1:
            raise ValueError("Expected at least five history steps, one forecast step and one channel")
        self.variant = variant
        self.spectral_model = _spectral_class()(lookback, horizon, channels, variant="full")
        self.spectral_model.requires_grad_(False)
        self.spectral_model.eval()
        self.register_buffer("spectral_source_seed", torch.full((), -1, dtype=torch.long))
        self._spectral_injected = False
        self.register_load_state_dict_post_hook(self._restore_spectral_source)

        widths = torch.as_tensor([min(width, lookback) for width in SCALES])
        time = torch.arange(lookback)
        end = time + 1
        start = (end[None, :] - widths[:, None]).clamp_min(0)
        self.register_buffer("smooth_start", start, persistent=False)
        self.register_buffer("smooth_count", end - start, persistent=False)
        self.register_buffer("fixed_scale", torch.tensor([0.0, 1.0, 0.0]), persistent=False)
        self.scale_bias = nn.Parameter(torch.tensor([-1.0, 0.0, 0.5]))
        # Weigh a shorter trend more heavily in a window with stronger recent changes.
        self.scale_features = nn.Parameter(torch.tensor([[0.5, 0.0, -0.5], [0.0, 0.0, 0.0]]))
        self.level_fraction = nn.Parameter(torch.tensor(0.0))
        self.slope_fraction = nn.Parameter(torch.full((len(SCALES),), -2.0))

        slope = torch.zeros(lookback, len(SCALES))
        for column, width in enumerate(widths.tolist()):
            trailing_time = time[-width:].float()
            trailing_time -= trailing_time.mean()
            slope[-width:, column] = trailing_time / trailing_time.square().sum()
        lead = torch.arange(1, horizon + 1, dtype=torch.float32)
        tau = (widths.float() / 2).clamp_min(2)[:, None]
        self.register_buffer("slope_steps", -tau * torch.expm1(-lead / tau), persistent=False)
        self.register_buffer("slope_weights", slope, persistent=False)
        self.register_buffer("cross_damping", torch.rsqrt(1 + lead / 97), persistent=False)

        # The residual has a direct learned weight for each history-to-lead pair.
        # Sample the smooth trend on 32 knots to keep its projection small.
        trend_knots = min(32, lookback)
        knots = torch.linspace(0, lookback - 1, trend_knots).round().long()
        self.register_buffer("trend_knots", knots, persistent=False)
        self.season_lag = nn.Linear(lookback, horizon, bias=False)
        self.trend_lag = nn.Linear(trend_knots, horizon, bias=False)
        nn.init.zeros_(self.season_lag.weight)
        nn.init.zeros_(self.trend_lag.weight)

        history_lags = [lookback - lag for lag in CROSS_LAGS if lag <= lookback]
        self.register_buffer("history_lags", torch.tensor(history_lags), persistent=False)
        rank = min(8, channels)
        self.cross_encode = nn.Parameter(torch.empty(channels, rank))
        self.cross_decode = nn.Parameter(torch.zeros(rank, channels))
        self.cross_lag = nn.Linear(len(history_lags), horizon, bias=False)
        nn.init.normal_(self.cross_encode, std=1 / math.sqrt(channels))

    def train(self, mode=True):
        super().train(mode)
        self.spectral_model.eval()
        return self

    def _restore_spectral_source(self, module, incompatible_keys):
        self._spectral_injected = int(self.spectral_source_seed.item()) != -1

    def load_spectral(self, state_dict, source_seed=None):
        """Inject a trained v3 full checkpoint, including its training-calibrated period."""
        self.spectral_model.load_state_dict(state_dict, strict=True)
        self.spectral_source_seed.fill_(-2 if source_seed is None else source_seed)
        self._spectral_injected = True

    @torch.no_grad()
    def calibrate(self, series, windows):
        """Calibrate a fresh spectral component using a complete training prefix."""
        if not self._spectral_injected:
            self.spectral_model.calibrate(series, windows)

    def _temporal_decompose(self, centered):
        difference = centered.diff(dim=-1).abs()
        activity = (difference[..., -12:].mean(dim=-1) + EPS).log()
        activity = (activity - (difference.mean(dim=-1) + EPS).log()).clamp(-3, 3)
        displacement = centered[..., -25:].mean(dim=-1).abs().clamp_max(3)
        features = torch.stack((activity, displacement), dim=-1)
        weights = torch.softmax(self.scale_bias + features @ self.scale_features, dim=-1)
        if self.variant == "single_scale":
            weights = self.fixed_scale.expand_as(weights)
        prefix = F.pad(centered.cumsum(dim=-1), (1, 0))
        right = prefix[..., 1:]
        trend = 0
        for index in range(len(SCALES)):
            average = (right - prefix.index_select(-1, self.smooth_start[index])) / self.smooth_count[index]
            trend = trend + weights[..., index:index + 1] * average
        return trend, weights

    def predict_temporal(self, x):
        """Trainable forecast that uses only the supplied history."""
        history = x.transpose(1, 2).float()
        reference = history[..., -1:]
        centered = history - reference
        deviations = centered - centered.mean(dim=-1, keepdim=True)
        scale = (deviations.square().mean(dim=-1, keepdim=True) + EPS).sqrt()
        normalized = centered / scale
        trend, weights = self._temporal_decompose(normalized)
        trend_end = trend[..., -1:]
        level = self.level_fraction.sigmoid() * trend_end
        slope = normalized @ self.slope_weights
        damped_slope = (weights * slope * self.slope_fraction.sigmoid()) @ self.slope_steps
        season = self.season_lag(normalized - trend)
        trend_lags = trend.index_select(-1, self.trend_knots) - trend_end
        forecast = level + damped_slope + season + self.trend_lag(trend_lags)
        if self.variant != "no_cross_lag":
            past = normalized.index_select(-1, self.history_lags).transpose(1, 2)
            latent = (past @ self.cross_encode).transpose(1, 2)
            projected = self.cross_lag(latent).transpose(1, 2)
            cross = (projected @ self.cross_decode).transpose(1, 2)
            forecast = forecast + cross * self.cross_damping
        return (reference + scale * forecast).transpose(1, 2)

    @torch.no_grad()
    def predict_spectral(self, x):
        """Return the complete frozen v3 forecast in the original input scale."""
        return self.spectral_model(x)

    def components(self, x):
        return self.predict_temporal(x), self.predict_spectral(x)

    def forward(self, x):
        if self.variant == "temporal_only":
            return self.predict_temporal(x)
        if self.variant == "spectral_only":
            return self.predict_spectral(x)
        temporal, spectral = self.components(x)
        return (temporal + spectral) / 2
