"""Global shrinkage on the published channel model and its seed-matched anchor."""
import math

from torch import nn
from .lag import Model as LagNetwork


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant != "full":
            raise ValueError(f"Unsupported calibrated route-two variant: {variant}")
        self.net = LagNetwork(lookback, horizon, channels, variant="full")
        self.net.requires_grad_(False)
        self.set_gain(0.0)
        self.eval()

    def load_network(self, state):
        self.net.load_state_dict(state, strict=True)
        return self

    def set_gain(self, beta):
        beta = float(beta)
        if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
            raise ValueError("The correction gain must be finite and lie in [0, 1].")
        self.gain = beta

    def get_extra_state(self):
        return self.gain

    def set_extra_state(self, state):
        self.set_gain(state)

    def components(self, x):
        """Frozen anchor a and raw bounded network correction d, both [batch, lead, channel]."""
        anchor, delta, _, _, _ = self.net.components(x)
        return anchor.transpose(1, 2), delta.transpose(1, 2)

    def forward(self, x):
        if self.gain == 0.0:
            return self.net.backbone(x).transpose(1, 2)
        anchor, delta = self.components(x)
        return anchor + self.gain * delta
