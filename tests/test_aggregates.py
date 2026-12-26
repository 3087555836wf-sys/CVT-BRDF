"""Coverage, failure accounting and score boundary cases."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cvt_brdf.channel import LEVELS, SEEDS
from cvt_brdf.data import CONFIG
from cvt_brdf.experiment import save_csv
from cvt_brdf.paired import paired
from cvt_brdf.report import summarize


class PopulationTests(unittest.TestCase):
    def test_coverage_and_failure(self):
        with (CONFIG / "materials.csv").open() as f:
            names = [r["material"] for r in csv.DictReader(f)]
        with (CONFIG / "bg745.csv").open() as f:
            frozen = {(r["material"], int(r["seed"])) for r in csv.DictReader(f)}
        records = []
        for level in [None, *LEVELS]:
            for n in names:
                for s in SEEDS:
                    keep = (n, s) in frozen
                    records.append(
                        dict(
                            material=n,
                            seed=s,
                            jsr=level,
                            kind="background" if level is None else "bg",
                            status="SUCCESS" if keep else "INVALID_OUTPUT",
                            RMS_LogE=(1 if level is None else 2) if keep else None,
                        )
                    )
        rows = summarize(records, "bg", names)
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["pairs"] for r in rows], [745] * 5)
        with TemporaryDirectory() as folder:
            a = Path(folder) / "a.csv"
            b = Path(folder) / "b.csv"
            save_csv(a, rows)
            save_csv(b, [dict(r, RMS_LogE=r["RMS_LogE"] * 2) for r in rows])
            report = list(paired({"a": a, "b": b}, "bg"))
            self.assertEqual([r["score_pct"] for r in report[-2:]], [100.0, 50.0])
            self.assertEqual(report[-1]["increase_pct"], 100.0)
        with self.assertRaises(ValueError):
            summarize(records[:-1], "bg", names)
        next(r for r in records if r["status"] == "SUCCESS")["status"] = (
            "INVALID_OUTPUT"
        )
        with self.assertRaises(ValueError):
            summarize(records, "bg", names)
