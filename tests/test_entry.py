"""A one-material fixture checks the real CLI path, not a mock decoder."""

import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from cvt_brdf.codec import sha
from cvt_brdf.experiment import run
from cvt_brdf.model import VAE
from cvt_brdf.tables import read


class CommandTest(unittest.TestCase):
    def test_evaluate_one_table(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            pt = root / "random.pt"
            torch.manual_seed(42)
            torch.save(VAE(latent_dim=7).state_dict(), pt)
            args = argparse.Namespace(
                action="quality",
                d=7,
                device="cpu",
                weights=pt,
                local=True,
                input=root,
                output=root / "run",
                export=False,
            )
            x = torch.full((3, 180, 90, 90), 0.1)
            with patch(
                "cvt_brdf.experiment.materials",
                side_effect=lambda folder: [("unit", x)],
            ):
                run(args)
            meta = json.loads((args.output / "run.json").read_text())
            self.assertFalse(meta["reference_identity"])
            self.assertEqual(meta["checkpoint_sha256"], sha(pt))
            records = read(args.output / "records.csv")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["material"], "unit")
            self.assertEqual(records[0]["checkpoint_sha256"], sha(pt))
            self.assertGreaterEqual(float(records[0]["RMS_LogE"]), 0.0)
