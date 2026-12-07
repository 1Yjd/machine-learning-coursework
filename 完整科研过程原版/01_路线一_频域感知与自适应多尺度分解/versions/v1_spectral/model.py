"""FITS-style low-rank complex interpolation with non-affine RIN."""

import math

import torch
from torch import nn
from torch.nn import functional as F


RIN_EPS = 1e-5


def normalize(x):
    mean = x.mean(dim=-1, keepdim=True)
    centered = x - mean
    scale = (centered.square().mean(dim=-1, keepdim=True) + RIN_EPS).sqrt()
    return centered / scale, mean, scale


class SpectralInterpolation(nn.Module):
    """Map non-DC input bins to the longer reconstruction grid."""

    def __init__(self, lookback, horizon, rank=8):
        super().__init__()
        self.lookback = lookback
        self.total = lookback + horizon
        self.input_bins = min(32, (lookback - 1) // 2)
        self.output_bins = min(
            (self.total - 1) // 2,
            math.ceil(self.total * self.input_bins / lookback),
        )
        self.input_weight = nn.Parameter(torch.empty(rank, self.input_bins, 2))
        self.output_weight = nn.Parameter(torch.empty(self.output_bins, rank, 2))
        nn.init.normal_(self.input_weight, std=0.1 / math.sqrt(max(1, self.input_bins)))
        nn.init.normal_(self.output_weight, std=0.1 / math.sqrt(rank))

    def forward(self, x):
        spectrum = torch.fft.rfft(x.contiguous(), dim=-1, norm="ortho")
        spectrum = spectrum[..., 1 : 1 + self.input_bins].contiguous()
        input_weight = torch.view_as_complex(self.input_weight)
        output_weight = torch.view_as_complex(self.output_weight)
        compact = (spectrum @ input_weight.T) @ output_weight.T
        high_padding = self.total // 2 - self.output_bins
        spectrum = F.pad(compact, (1, high_padding))
        reconstructed = torch.fft.irfft(spectrum, n=self.total, dim=-1, norm="ortho")
        return reconstructed[..., self.lookback :]


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant != "full":
            raise ValueError(f"Unknown v1 variant {variant!r}")
        self.spectral = SpectralInterpolation(lookback, horizon)

    def forward(self, x):
        normalized, mean, scale = normalize(x.transpose(1, 2))
        forecast = self.spectral(normalized)
        return (forecast * scale + mean).transpose(1, 2)
