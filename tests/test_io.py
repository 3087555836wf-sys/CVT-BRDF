import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import torch

from cvt_brdf.codec import read_binary, write_binary
from cvt_brdf.data import CONFIG
from cvt_brdf.experiment import read_code
from cvt_brdf.render import render


class BoundaryTests(unittest.TestCase):
    def test_wire_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x.bin"
            np.arange(7, dtype="<f4").tofile(f)
            self.assertEqual(read_code(f, 7).tolist(), list(range(7)))
            with f.open("ab") as out:
                out.write(b"x")
            with self.assertRaises(ValueError):
                read_code(f, 7)

    def test_axis_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.binary"
            x = torch.zeros(3, 180, 90, 90)
            x[1, 13, 6, 4] = 17.0
            write_binary(p, x)
            raw = np.memmap(p, dtype="<f8", offset=12, mode="r", shape=(3, 90, 90, 180))
            self.assertEqual(raw[1, 4, 6, 13], 17.0)
            del raw
            self.assertTrue(torch.equal(x, read_binary(p)))

    @patch("cvt_brdf.render.subprocess.run")
    def test_scene_configuration_only(self, mock):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = [folder / x for x in ("sample.binary", "mesh.obj", "light.exr")]
            for f in paths:
                f.touch()
            binary, mesh, light = paths
            out = folder / "frame.exr"
            render("mitsuba", CONFIG / "bunny.xml", binary, out, mesh, light)
            tree = ET.parse(out.with_suffix(".xml"))
            attrs = {v.get("value") for v in tree.findall(".//string")}
            self.assertTrue({str(f.resolve()) for f in paths} <= attrs)
            mock.assert_called_once()
            self.assertEqual(mock.call_args.args[0][1:3], ["-p", "1"])
