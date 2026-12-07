"""Locally centered lag views with a rank-four residual on an anchored DLinear."""
import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant not in {"full", "zero_shift", "self_only", "unprotected"}:
            raise ValueError(f"Unknown variant {variant}")
        self.lookback, self.horizon, self.channels = lookback, horizon, channels
        self.variant = variant
        self.Linear_Seasonal = nn.Linear(lookback, horizon)
        self.Linear_Trend = nn.Linear(lookback, horizon)
        train_anchor = variant == "unprotected"
        self.Linear_Seasonal.requires_grad_(train_anchor)
        self.Linear_Trend.requires_grad_(train_anchor)

        # In the shared benchmark ILI has 104 weeks of context, other tasks 336 steps.
        self.widths = (2, 4) if lookback == 104 else (4, 16)
        self.offsets = (0, 1, 2, 4) if lookback == 104 else (0, 1, 6, 24)
        self.view_specs = [(b, 0 if variant == "zero_shift" else d)
                           for b in self.widths for d in self.offsets]
        # Left boundary replication is used only for short synthetic histories.
        indices, coefficients = [], []
        for width, offset in self.view_specs:
            edges = torch.arange(17) * width + lookback - offset - 16 * width
            indices.append(edges.clamp(0, lookback))
            coefficients.append((-edges).clamp_min(0))
        self.register_buffer("edges", torch.stack(indices).flatten())
        self.register_buffer("left_pad", torch.stack(coefficients).float())
        self.register_buffer("bin_width", torch.tensor([b for b, _ in self.view_specs]).view(8, 1))
        # Multiply the learned gate by zero for a pointwise anchor identity check.
        self.register_buffer("gate_multiplier", torch.tensor(1.0))
        self.ranges = tuple((k * horizon // 3, (k + 1) * horizon // 3) for k in range(3))
        self.query = nn.Linear(lookback, 16, bias=False)
        self.source = nn.Linear(16, 4, bias=False)
        self.target = nn.Linear(16, 4, bias=False)
        self.source_prior = nn.Parameter(torch.zeros(channels, 4))
        self.target_prior = nn.Parameter(torch.zeros(channels, 4))
        self.attention = nn.Linear(16, 3 * 8)
        self.gate = nn.Linear(16, 3)
        self.decode = nn.Linear(16, horizon, bias=False)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)
        nn.init.zeros_(self.decode.weight)

    @torch.no_grad()
    def anchor_dlinear(self, checkpoint_state_dict):
        for name in ("Linear_Seasonal", "Linear_Trend"):
            block = {k: checkpoint_state_dict[f"{name}.{k}"] for k in ("weight", "bias")}
            getattr(self, name).load_state_dict(block, strict=True)

    def backbone(self, x):
        # Match the archived DLinear's input strides and order of operations.
        padded = torch.cat((x[:, :1].repeat(1, 12, 1), x, x[:, -1:].repeat(1, 12, 1)), 1)
        trend = F.avg_pool1d(padded.transpose(1, 2), 25, stride=1).transpose(1, 2)
        return self.Linear_Seasonal((x - trend).transpose(1, 2)) + self.Linear_Trend(trend.transpose(1, 2))

    def local_views(self, history):
        prefix = F.pad(history.cumsum(-1), (1, 0))
        values = prefix.index_select(-1, self.edges).unflatten(-1, (8, 17))
        if self.lookback < max(b * 16 + d for b, d in self.view_specs):
            values = values - history[..., :1, None] * self.left_pad
        means = values.diff(dim=-1) / self.bin_width
        return means - means.mean(-1, keepdim=True)

    def representations(self, x):
        history = x.transpose(1, 2)
        views = self.local_views(history)  # B,C,V,D
        query = self.query(history - history.mean(-1, keepdim=True))
        sender = self.source(views) + self.source_prior[:, None, :]
        receiver = (self.target(query) + self.target_prior).tanh()
        receiver = receiver / receiver.abs().sum(-1, keepdim=True).clamp_min(1)
        if self.variant == "self_only":
            mixed = (sender.sigmoid() * receiver.unsqueeze(2)).sum(-1, keepdim=True) * views
        else:
            weights = sender.softmax(dim=1)
            factors = torch.einsum("bcvr,bcvd->bvrd", weights, views)
            mixed = torch.einsum("bcr,bvrd->bcvd", receiver, factors)
        attention = self.attention(query).unflatten(-1, (3, 8)).softmax(-1)
        hidden = torch.matmul(attention, mixed)
        gate = self.gate(query).sigmoid() * self.gate_multiplier
        return hidden, gate, attention

    def components(self, x):
        base = self.backbone(x)
        hidden, gate, attention = self.representations(x)
        raw = torch.cat([F.linear(hidden[:, :, k], self.decode.weight[a:b])
                         for k, (a, b) in enumerate(self.ranges)], dim=-1)
        # Anchor motion relative to the latest level, in train-standardized units.
        scale = (base.detach() - x[:, -1, :, None].detach()).square().mean(-1, keepdim=True).sqrt()
        scale = .5 * scale.clamp(.1, 4.)
        if self.variant == "unprotected":
            correction = raw
        else:
            bounded = raw.tanh() * scale
            correction = torch.cat([gate[..., k:k+1] * bounded[..., a:b]
                                    for k, (a, b) in enumerate(self.ranges)], dim=-1)
        return base, correction, scale, gate, attention

    def forward(self, x):
        base, correction, scale, _, _ = self.components(x)
        if self.training and self.variant != "unprotected":
            self._penalty = .01 * (correction / scale).square().mean()
        return (base + correction).transpose(1, 2)

    def training_penalty(self, x):
        if self.variant == "unprotected":
            return x.new_zeros(())
        return self._penalty

    @torch.no_grad()
    def diagnostics(self, x):
        _, correction, scale, gate, attention = self.components(x)
        relative = correction.abs() / scale
        effective_gate = torch.ones_like(gate) if self.variant == "unprotected" else gate
        info = {"gate_mean": effective_gate.mean((1, 2)), "anchor_scale": scale.mean((1, 2)),
                "correction_rms": correction.square().mean((1, 2)).sqrt(),
                "relative_correction_mean": relative.mean((1, 2)),
                "relative_correction_max": relative.amax((1, 2)),
                "view_entropy": -(attention * attention.clamp_min(1e-12).log()).sum(-1).mean((1, 2))}
        for i in range(8):
            info[f"attention_view_{i}"] = attention[..., i].mean((1, 2))
        return info
