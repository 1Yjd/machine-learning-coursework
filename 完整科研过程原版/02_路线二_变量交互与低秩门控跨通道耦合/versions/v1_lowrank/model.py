"""DLinear with a phase-sensitive, rank-four cross-channel residual."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in {"full", "self_only", "uniform", "base_only"}:
            raise ValueError("Unknown communication variant: " + str(variant))
        self.lookback, self.horizon, self.channels = lookback, horizon, channels
        self.variant = variant
        self.Linear_Seasonal = nn.Linear(lookback, horizon)
        self.Linear_Trend = nn.Linear(lookback, horizon)
        self.embed = nn.Linear(lookback, 16, bias=False)
        self.source = nn.Linear(16, 4, bias=False)
        self.target = nn.Linear(16, 4, bias=False)
        self.source_prior = nn.Parameter(torch.zeros(channels, 4))
        self.target_prior = nn.Parameter(torch.zeros(channels, 4))
        self.decode = nn.Linear(16, horizon, bias=False)
        with torch.no_grad():
            # Independent coordinates for the two phases of a 24-sample wave.
            # Other rows start as multiple periods and recent history summaries.
            t = torch.arange(lookback, dtype=self.embed.weight.dtype)
            for j, period in enumerate((24, 12, 48, 96, 7)):
                angle = (2 * math.pi / period) * t
                self.embed.weight[2*j].copy_(angle.cos() * (2 / lookback))
                self.embed.weight[2*j+1].copy_(angle.sin() * (2 / lookback))
            for j, width in enumerate((1, 4, 8, 24, 96, lookback), 10):
                width = min(width, lookback)
                self.embed.weight[j].zero_()
                self.embed.weight[j, -width:].fill_(1 / width)
            self.decode.weight.zero_()

    def backbone(self, history):
        trend = F.avg_pool1d(F.pad(history, (12, 12), mode="replicate"),
                             kernel_size=25, stride=1)
        return self.Linear_Seasonal(history - trend) + self.Linear_Trend(trend)

    def components(self, x):
        history = x.transpose(1, 2).contiguous()
        base = self.backbone(history)
        z = self.embed(history)
        scores = self.source(z) + self.source_prior
        b = (self.target(z) + self.target_prior).tanh()
        b = b / b.abs().sum(dim=-1, keepdim=True).clamp_min(1)
        if self.variant == "self_only":
            # Softmax over peers would retain a cross-input dependence even
            # on the diagonal. Normalize each source independently here.
            own_a = scores.sigmoid()
            mixed = (b * own_a).sum(dim=-1, keepdim=True) * z
        else:
            a = (torch.ones_like(scores) / self.channels
                 if self.variant == "uniform" else scores.softmax(dim=1))
            factors = torch.bmm(a.transpose(1, 2), z)
            mixed = torch.bmm(b, factors)
        return base, z, mixed, self.decode(mixed)

    def forward(self, x):
        if self.variant == "base_only":
            return self.backbone(x.transpose(1, 2).contiguous()).transpose(1, 2)
        base, _, _, correction = self.components(x)
        return (base + correction).transpose(1, 2)

    @torch.no_grad()
    def diagnostics(self, x):
        base, z, mixed, correction = self.components(x)
        if self.variant == "base_only":
            correction = torch.zeros_like(correction)
        return {
            "correction_rms": correction.square().mean((1, 2)).sqrt(),
            "correction_relative": correction.norm(dim=-1).div(
                base.norm(dim=-1).clamp_min(1e-6)).mean(1),
            "affinity": F.cosine_similarity(z, mixed, dim=-1, eps=1e-6).mean(1),
        }
