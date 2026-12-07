"""Global shrinkage on the published channel model and its seed-matched anchor."""
import hashlib
import json
import math
from pathlib import Path
from types import ModuleType

import torch
from torch import nn


HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v3_lag_stabilized"


def _archived_class():
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    sources = {}
    for filename, expected in config["v3_sources_sha256_lf"].items():
        source = (V3 / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != expected:
            raise RuntimeError(f"Archived route-two source differs: {filename}")
        sources[filename] = source
    # Execute the verified bytes and leave the archived directory read-only.
    module = ModuleType("_archived_r2_v3")
    module.__file__ = str(V3 / "model.py")
    exec(compile(sources["model.py"], module.__file__, "exec"), module.__dict__)
    return module.Model


def _verified_state(path, expected):
    with Path(path).open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
        if sha.hexdigest() != expected:
            raise ValueError(f"Archived checkpoint digest differs: {path}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


class Model(nn.Module):
    def __init__(self, lookback, horizon, channels, variant="full"):
        super().__init__()
        if variant != "full":
            raise ValueError(f"Unsupported calibrated route-two variant: {variant}")
        self.net = _archived_class()(lookback, horizon, channels, variant="full")
        self.net.requires_grad_(False)
        self.set_gain(0.0)
        self.eval()

    def load_archived(self, v3_path, anchor_path, *, checkpoint_sha256, anchor_sha256):
        """Hashes come from the same seed/dataset/horizon full-v3 validation record."""
        state = _verified_state(v3_path, checkpoint_sha256)
        anchor = _verified_state(anchor_path, anchor_sha256)
        for layer in ("Linear_Seasonal", "Linear_Trend"):
            for member in ("weight", "bias"):
                key = f"{layer}.{member}"
                if state[key].dtype != anchor[key].dtype or not torch.equal(state[key], anchor[key]):
                    raise ValueError(f"Archived v3 and DLinear anchors disagree: {key}")
        self.net.load_state_dict(state, strict=True)
        self.set_gain(0.0)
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
        """Frozen anchor a and raw bounded v3 correction d, both [batch, lead, channel]."""
        anchor, delta, _, _, _ = self.net.components(x)
        return anchor.transpose(1, 2), delta.transpose(1, 2)

    def forward(self, x):
        if self.gain == 0.0:
            return self.net.backbone(x).transpose(1, 2)
        anchor, delta = self.components(x)
        return anchor + self.gain * delta
