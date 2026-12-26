"""Test the archived aggregation independently of neural inference."""

import unittest
from pathlib import Path

from cvt_brdf.replay import aggregate
from cvt_brdf.tables import rebuild


class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(__file__).resolve().parents[1] / "results"
        cls.first, cls.second = rebuild(cls.folder)

    def test_cvt_column(self):
        row = self.first[0]
        self.assertEqual(row["method"], "CVT7")
        self.assertEqual(round(row["MB"] * 1e6), 2640737)
        self.assertEqual(round(row["RMS_LogE"], 4), 0.5213)
        self.assertEqual(round(row["MAE"], 1), 1538.3)
        self.assertEqual(round(row["MSE_1e8"], 2), 3.38)
        self.assertEqual(round(row["RMSE"]), 10178)
        self.assertEqual(round(row["PSNR"], 2), 48.10)
        self.assertEqual(round(row["DeltaE_ITP"], 3), 1.650)
        self.assertEqual(len(self.first), 7)

    def test_paired_channels(self):
        only = aggregate(self.folder / "cvt7.csv")
        self.assertEqual(len(self.second), 30)
        for kind, expected in (
            ("gaussian", [0.5246, 0.5271, 0.5446, 0.7566, 1.8659]),
            ("bg", [0.5245, 0.5261, 0.5441, 0.7289, 1.2721]),
        ):
            group = [
                r for r in self.second if r["channel"] == kind and r["method"] == "CVT7"
            ]
            self.assertEqual([round(r["error"], 4) for r in group], expected)
            for r in group:
                self.assertAlmostEqual(
                    only[f"{kind}/{r['jsr']}"]["RMS_LogE"], r["error"]
                )
                if r["jsr"] != "background":
                    self.assertEqual(r["score_pct"], 100)

    def test_reported_comparisons(self):
        # The five most recent baselines exclude Deep, not the smallest receiver.
        shared = (
            sum(r["MB"] for r in self.first if r["method"] not in ("CVT7", "Deep7")) / 5
        )
        self.assertEqual(round(shared, 3), 35.366)
        self.assertEqual(round((1 - self.first[0]["MB"] / shared) * 100, 1), 92.5)
        additive = next(r for r in self.first if r["method"] == "Additive7")
        self.assertEqual(round(self.first[0]["PSNR"] - additive["PSNR"], 2), 11.08)
        for method, value in [("CVT7", 0.8457), ("SN7", None), ("Additive7", None)]:
            block = [
                r
                for r in self.second
                if r["method"] == method and r["jsr"] != "background"
            ]
            self.assertEqual(len(block), 8)
            if value is not None:
                self.assertEqual(round(sum(r["error"] for r in block) / 8, 4), value)
