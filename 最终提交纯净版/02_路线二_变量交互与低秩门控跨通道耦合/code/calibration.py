"""Validation-only scalar ridge calibration from streaming sufficient statistics."""
import json
import math
from pathlib import Path


CONFIG = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


def _moments(row):
    if row is None or row.get("windows", 0) < 1 or row.get("elements", 0) < 1:
        return None
    values = tuple(float(row[k]) for k in ("ee", "ed", "dd"))
    if not all(map(math.isfinite, values)):
        return None
    ee, _, dd = values
    return values if ee > 0 and dd >= 0 else None


def _relative_gain(moments, gain):
    if moments is None:
        return None
    ee, ed, dd = moments
    # Direct difference avoids cancellation between two nearly equal MSEs.
    return -(2.0 * ed * gain + dd * gain**2) / ee


def fit_calibrator(stats):
    """Fit on early, certify on late, and return the fixed gain and an auditable trace.

    Each row supplies counts and elementwise means ee=E[(a-y)^2],
    ed=E[(a-y)d], dd=E[d^2]. Rows with no valid targets may be absent.
    The optional full row is consulted only after the decision.
    """
    early, late = (_moments(stats.get(k)) for k in ("early", "late"))
    ridge = None
    candidate = 0.0
    if early is None:
        reason = "unsupported_early_block"
    elif early[2] == 0:
        reason = "zero_early_correction_energy"
    else:
        _, ed, dd = early
        ridge = CONFIG["ridge_fraction"] * dd
        candidate = min(1.0, max(0.0, -ed / (dd + ridge)))
        if late is None:
            reason = "unsupported_late_block"
        elif candidate == 0:
            reason = "zero_ridge_candidate"
        elif _relative_gain(early, candidate) < CONFIG["minimum_relative_gain_each_block"]:
            reason = "insufficient_early_gain"
        elif _relative_gain(late, candidate) < CONFIG["minimum_relative_gain_each_block"]:
            reason = "insufficient_late_gain"
        else:
            reason = "accepted"
    beta = candidate if reason == "accepted" else 0.0
    trace = {"reason": reason, "ridge": ridge, "candidate": candidate, "beta": beta,
             "minimum_relative_gain": CONFIG["minimum_relative_gain_each_block"], "blocks": {}}
    for key, moments in (("early", early), ("late", late), ("full", _moments(stats.get("full")))):
        row = stats.get(key) or {}
        trace["blocks"][key] = {
            "windows": row.get("windows", 0), "elements": row.get("elements", 0),
            "unscaled_relative_gain": _relative_gain(moments, 1.0),
            "candidate_relative_gain": _relative_gain(moments, candidate),
            "applied_relative_gain": _relative_gain(moments, beta),
        }
    return beta, trace
