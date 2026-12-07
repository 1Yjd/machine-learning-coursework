"""Rank-four residual with out-of-time, affinity and magnitude protection."""
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


here = Path(__file__).resolve().parent
LowRank = local_module("route2_lowrank", here.parent / "v1_lowrank" / "model.py").Model
probe = local_module("route2_probe", here / "calibration.py")


class Model(LowRank):
    def __init__(self, lookback, horizon, channels, variant="full"):
        if variant not in {"full", "open", "closed", "no_reliability", "no_affinity", "no_magnitude"}:
            raise ValueError("Unknown protection variant: " + str(variant))
        super().__init__(lookback, horizon, channels)
        self.protection_variant = variant
        self.intervals = probe.buckets(horizon)
        self.gate_bias = nn.Parameter(torch.zeros(3))
        self.gate_slope = nn.Parameter(torch.ones(3, 3))
        self.register_buffer("reliability_mean", torch.zeros(channels, 3))
        self.register_buffer("reliability_spread", torch.zeros(channels, 3))
        self.register_buffer("reliability_midrank", torch.zeros(channels, 3))
        self.register_buffer("weak_mask", torch.zeros(channels, 3, dtype=torch.bool))
        self.register_buffer("calibrated", torch.tensor(False))
        self.calibration_info = {}

    @torch.no_grad()
    def calibrate(self, series, windows):
        """Accept the official scaled train prefix [T,C] and original batch size."""
        gains, info = probe.measure(series, self.lookback, self.horizon, self.channels)
        mean = gains.mean(0)
        spread = gains.std(0, unbiased=True)
        score = mean - spread
        # Midranks distinguish severe losses even when the absolute score
        # saturates. Equal scores share one rank; no pairwise channel matrix.
        query = score.T.contiguous()
        ordered = query.sort(dim=1).values
        lower = torch.searchsorted(ordered, query)
        upper = torch.searchsorted(ordered, query, right=True)
        signed_rank = ((lower + upper).float() / self.channels - 1).T
        weak = score <= torch.quantile(score, .25, dim=0, keepdim=True)
        self.reliability_mean.copy_(mean)
        self.reliability_spread.copy_(spread)
        self.reliability_midrank.copy_(signed_rank)
        self.weak_mask.copy_(weak)
        self.calibrated.fill_(True)
        self.calibration_info = dict(info, original_batch_size=int(windows))
        return self.calibration_info

    def gate_components(self, base, z, mixed, correction):
        if not getattr(self, "_calibration_verified", False):
            if not bool(self.calibrated):
                raise RuntimeError("Calibrate on the training prefix or load a calibrated checkpoint first")
            self._calibration_verified = True
        affinity = F.cosine_similarity(z, mixed, dim=-1, eps=1e-6).abs().unsqueeze(-1)
        # RMS uses a positive floor, and stable gradients at a zero decoder.
        base_rms = torch.stack([torch.linalg.vector_norm(base[..., a:b], dim=-1) / (b-a)**.5
                                for a, b in self.intervals], dim=-1)
        corr_rms = torch.stack([torch.linalg.vector_norm(correction[..., a:b], dim=-1) / (b-a)**.5
                                for a, b in self.intervals], dim=-1)
        relative = corr_rms / base_rms.clamp_min(.1)
        absolute_score = ((self.reliability_mean - self.reliability_spread) / .05).tanh()
        score = (absolute_score + self.reliability_midrank) * .5
        wr, wa, wm = F.softplus(self.gate_slope).unbind(0)
        logit = self.gate_bias
        if self.protection_variant != "no_reliability":
            logit = logit + wr * score
        if self.protection_variant != "no_affinity":
            logit = logit + wa * affinity
        if self.protection_variant != "no_magnitude":
            logit = logit - wm * relative.log1p()
        gate = torch.sigmoid(logit).expand_as(relative)
        if self.protection_variant in {"closed", "open"}:
            gate = torch.full_like(gate, float(self.protection_variant == "open"))
        return gate, relative, affinity

    def forward(self, x):
        base, z, mixed, correction = self.components(x)
        gate, _, _ = self.gate_components(base, z, mixed, correction)
        out = torch.cat([base[..., a:b] + gate[..., k:k+1] * correction[..., a:b]
                         for k, (a, b) in enumerate(self.intervals)], dim=-1)
        return out.transpose(1, 2)

    @torch.no_grad()
    def diagnostics(self, x):
        base, z, mixed, correction = self.components(x)
        gate, relative, affinity = self.gate_components(base, z, mixed, correction)
        weak = self.weak_mask.to(gate.dtype)
        info = {"gate_mean": gate.mean((1, 2)), "affinity_abs": affinity.mean((1, 2)),
                "relative_before_gate": relative.mean((1, 2)),
                "relative_after_gate": (gate * relative).mean((1, 2)),
                "gate_weak": (gate * weak).sum((1, 2)) / weak.sum().clamp_min(1),
                "gate_other": (gate * (1-weak)).sum((1, 2)) / (1-weak).sum().clamp_min(1)}
        for k, name in enumerate(("near", "middle", "far")):
            info["gate_" + name] = gate[..., k].mean(1)
        return info
