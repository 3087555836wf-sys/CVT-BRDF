import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cvt_brdf.channel import LEVELS, SEEDS
from cvt_brdf.codec import load_model, read_binary
from cvt_brdf.data import CONFIG
from cvt_brdf.metrics import errors
from cvt_brdf.report import summarize
from cvt_brdf.tables import read


class MaterialContract(unittest.TestCase):
    def test_source_and_units(self):
        from collections import Counter

        xs = read(CONFIG / "materials.csv")
        self.assertEqual(sorted(Counter(r["source"] for r in xs).values()), [51, 100])
        for r in xs:
            self.assertEqual(len(bytes.fromhex(r["sha256"])), 32)
        names = {r["material"] for r in xs}
        for item, count in [("bunny", 7), ("calibration", 20)]:
            fixed = json.loads((CONFIG / (item + ".json")).read_text())
            self.assertTrue(set(fixed) <= names)
            self.assertEqual(len(set(fixed)), count)
            self.assertEqual(len(fixed), count)
        with TemporaryDirectory() as d:
            path = Path(d) / "arbitrary.pt"
            path.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                load_model(path)
            with self.assertRaises(ValueError):
                read_binary(path)

    def test_shared_directions_are_not_entries(self):
        gt = np.array([[1.0, 2.0, 3.0], [4.0, 2.0, 5.0]])
        np.testing.assert_almost_equal(errors(gt + 1, gt)["MAE"], 1)
        np.testing.assert_almost_equal(errors(gt + 1, gt)["RMSE"], 1)

    def test_population_matches(self):
        names = [r["material"] for r in read(CONFIG / "materials.csv")]
        frozen = {(r["material"], int(r["seed"])) for r in read(CONFIG / "bg745.csv")}
        records = [
            dict(
                kind="background" if db is None else "gaussian",
                jsr=db,
                material=n,
                seed=s,
                status="SUCCESS",
                RMS_LogE=(1.0 if (n, s) in frozen else 2.0),
            )
            for db in (None, *LEVELS)
            for n in names
            for s in SEEDS
        ]
        self.assertAlmostEqual(
            summarize(records, "gaussian", names)[0]["RMS_LogE"], (745 + 20) / 755
        )
        for r in records:
            if r["kind"] == "gaussian":
                r["kind"] = "bg"
        self.assertEqual(summarize(records, "bg", names)[0]["RMS_LogE"], 1.0)
