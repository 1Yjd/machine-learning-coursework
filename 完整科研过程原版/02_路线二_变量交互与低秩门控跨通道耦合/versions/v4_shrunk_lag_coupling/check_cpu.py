"""Run from this directory with python -B check_cpu.py. Synthetic data only."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from calibration import fit_calibrator


def row(ed, dd, ee=4.0):
    return dict(ee=ee, ed=ed, dd=dd, windows=4, elements=24)


class CalibrationTests(unittest.TestCase):
    def test_fit_and_diagnostics(self):
        stats = {"early": row(-0.8, 1), "late": row(-0.5, 1), "full": row(-0.65, 1)}
        beta, trace = fit_calibrator(stats)
        self.assertAlmostEqual(beta, 0.8 / 1.1)
        for name, block in stats.items():
            expected = -(2 * beta * block["ed"] + beta**2 * block["dd"]) / block["ee"]
            self.assertAlmostEqual(trace["blocks"][name]["applied_relative_gain"], expected)
        self.assertEqual(fit_calibrator({**stats, "full": row(1, 1)})[0], beta)
        self.assertEqual(fit_calibrator({**stats, "late": row(-0.8, 1)})[0], beta)

    def test_refuse_and_clip(self):
        for early, late in ((None, row(-1, 1)), (row(-1, 1), None), (row(0, 0), row(-1, 1)),
                            (row(0.2, 1), row(-1, 1)), (row(-0.8, 1), row(0.5, 1)),
                            (row(-0.001, 1), row(-1, 1)), (row(-1, 1), row(float("nan"), 1))):
            with self.subTest(early=early, late=late):
                self.assertEqual(fit_calibrator({"early": early, "late": late})[0], 0.0)
        self.assertEqual(fit_calibrator({"early": row(-2, 1), "late": row(-2, 1)})[0], 1.0)


class WrapperTests(unittest.TestCase):
    def test_archived_roundtrip_and_gate(self):
        import torch
        from model import Model
        torch.set_num_threads(1)
        torch.manual_seed(49)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            p, q = (Path(tmp) / name for name in ("v3.pt", "anchor.pt"))
            model = Model(104, 24, 7)
            model.net.decode.weight.normal_()
            old = model.net.state_dict()
            original_anchor = {k: v for k, v in old.items() if k.startswith("Linear_")}
            torch.save(old, p)
            torch.save(original_anchor, q)
            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            kw = {"checkpoint_sha256": digest(p), "anchor_sha256": digest(q)}
            wrapped = Model(104, 24, 7).load_archived(p, q, **kw)
            x = torch.randn(4, 104, 7)
            a, d = wrapped.components(x)
            self.assertFalse(any(w.requires_grad for w in wrapped.parameters()))
            self.assertGreater(d.square().sum().item(), 0)
            with mock.patch.object(wrapped.net, "representations", side_effect=AssertionError):
                self.assertTrue(torch.equal(wrapped(x), a))
            wrapped.set_gain(1)
            self.assertTrue(torch.equal(wrapped(x), model.net(x)))
            wrapped.set_gain(0.375)
            self.assertTrue(torch.equal(wrapped(x), a + 0.375 * d))
            reloaded = Model(104, 24, 7)
            reloaded.load_state_dict(wrapped.state_dict(), strict=True)
            self.assertTrue(torch.equal(reloaded(x), wrapped(x)))
            for bad in (-0.1, 1.2, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    wrapped.set_gain(bad)
            with self.assertRaisesRegex(ValueError, "digest"):
                wrapped.load_archived(p, q, **{**kw, "checkpoint_sha256": "0" * 64})
            original_anchor["Linear_Trend.bias"] = original_anchor["Linear_Trend.bias"] + 1
            torch.save(original_anchor, q)
            with self.assertRaisesRegex(ValueError, "disagree"):
                wrapped.load_archived(p, q, **{**kw, "anchor_sha256": digest(q)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
