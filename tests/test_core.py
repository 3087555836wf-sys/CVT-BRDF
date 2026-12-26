"""No network, training or external assets."""

import csv
import unittest

import numpy as np

from cvt_brdf.channel import angles, calibrate, transmit
from cvt_brdf.data import CONFIG
from cvt_brdf.metrics import full
from cvt_brdf.render import image_metrics


class ProtocolTests(unittest.TestCase):
    def test_sampling(self):
        gt = np.ones((3, 9000))
        gt[2, :100] = -1
        a = angles("test", gt)
        self.assertEqual(len(set(a)), 8192)
        self.assertGreaterEqual(a.min(), 100)
        np.testing.assert_array_equal(a, angles("test", gt))

    def test_signal(self):
        d = 7
        codes = {str(i): np.arange(d, dtype="f") + i for i in range(20)}
        cal = calibrate(codes, list(codes))
        a, _ = transmit(codes["0"], cal, "test", 2026, "background", None)
        b, mask = transmit(codes["0"], cal, "test", 2026, "bg", -30)
        self.assertEqual(len(mask), (d + 1) // 2)
        if not mask.any():
            np.testing.assert_array_equal(a, b)
        for kind in ("bg", "gaussian"):
            x, _ = transmit(codes["1"], cal, "test", 2027, kind, -10)
            y, _ = transmit(codes["1"], cal, "test", 2027, kind, -10)
            np.testing.assert_array_equal(x, y)

    def test_domain(self):
        x = np.ones((3, 2))
        x[0, 1] = -1
        self.assertEqual(full(np.ones_like(x), x)["RMS_LogE"], 0)
        with self.assertRaises(ValueError):
            full(-np.ones_like(x), x)

    def test_linear_peak(self):
        a = np.full((3, 3, 3), 2.0)
        b = image_metrics(a, a / 2)
        self.assertAlmostEqual(b["PSNR"], 6.020599913, places=7)
        self.assertEqual(image_metrics(a, a)["DeltaE_ITP"], 0)

    def test_population(self):
        with (CONFIG / "bg745.csv").open() as f:
            keys = {(r["material"], r["seed"]) for r in csv.DictReader(f)}
        self.assertEqual(len(keys), 745)
        self.assertEqual(len({n for n, s in keys}), 151)
