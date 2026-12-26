"""Licensed inputs not needed to check historical receipt coverage."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cvt_brdf.data import CONFIG
from cvt_brdf.experiment import save_csv
from cvt_brdf.receipts import check
from cvt_brdf.tables import read


class ReceiptTests(unittest.TestCase):
    def test_receipts(self):
        folder = Path(__file__).resolve().parents[1] / "results"
        file = folder / "received_sha256.csv"
        self.assertEqual(check(file, file), 4530)
        rows = read(file)
        rows[1]["received_code_sha256"] = "0" * 64
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            save_csv(bad, rows)
            with self.assertRaises(ValueError):
                check(bad, file)

    def test_deployment(self):
        folder = Path(__file__).resolve().parents[1] / "results"
        deps = read(folder / "receiver_bytes.csv")
        self.assertEqual(len(deps), 4)
        self.assertEqual(sum(int(r["bytes"]) for r in deps), 2640737)
        self.assertEqual(len({r["sha256"] for r in deps}), 4)
        self.assertEqual(
            len({r["material"] for r in read(CONFIG / "materials.csv")}), 151
        )
