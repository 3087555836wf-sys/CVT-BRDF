"""Run a user-supplied Mitsuba 0.6 scene and compare linear RGB frames."""

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def render(exe, template, binary, out, mesh=None, light=None):
    tree = ET.parse(template)
    node = tree.find(".//bsdf[@type='merl']/string[@name='binary']")
    if node is None:
        raise ValueError("Expected the merl BSDF plugin")
    node.set("value", str(Path(binary).resolve()))
    for kind, asset in [("shape", mesh), ("emitter", light)]:
        if asset is not None:
            if not asset.is_file():
                raise FileNotFoundError(asset)
            tree.find(f".//{kind}/string[@name='filename']").set(
                "value", str(asset.resolve())
            )
    for name, value in [
        ("width", "224"),
        ("height", "224"),
        ("componentFormat", "float32"),
    ]:
        tag = tree.find(f".//sensor/film/*[@name='{name}']")
        if tag is None or tag.get("value") != value:
            raise ValueError(name)
    if (
        tree.find(".//sensor/sampler").get("type") != "ldsampler"
        or tree.find(".//sensor/sampler/integer[@name='sampleCount']").get("value")
        != "1024"
    ):
        raise ValueError("Sampler mismatch")
    xml = Path(out).with_suffix(".xml")
    if xml.exists() or Path(out).exists():
        raise FileExistsError(out)
    tree.write(xml, encoding="utf-8", xml_declaration=True)
    subprocess.run([str(exe), "-p", "1", str(xml), "-o", str(out)], check=True)


def itp(rgb):
    # Linear RGB to BT.2100 primaries and LMS, followed by PQ and ITP.
    a = np.clip(rgb.astype(float) * (179.0 / 10000), 0, 1)
    b = (
        a
        @ np.array(
            [
                [0.6274, 0.3293, 0.0433],
                [0.0691, 0.9195, 0.0114],
                [0.0164, 0.088, 0.8956],
            ]
        ).T
    )
    lms = (
        b @ (np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096).T
    )
    power = np.clip(lms, 0, 1) ** (2610 / 16384)
    pq = ((3424 / 4096 + 2413 / 128 * power) / (1 + 2392 / 128 * power)) ** (2523 / 32)
    return (
        pq
        @ (
            np.array([[2048, 2048, 0], [3305, -6806.5, 3503.5], [17933, -17390, -543]])
            / 4096
        ).T
    )


def image_metrics(gt, pred):
    if (
        gt.shape != pred.shape
        or gt.ndim != 3
        or gt.shape[-1] != 3
        or not np.isfinite(gt).all()
        or not np.isfinite(pred).all()
        or gt.max() <= 0
    ):
        raise ValueError("Invalid RGB images")
    mse = np.mean((gt.astype(float) - pred.astype(float)) ** 2)
    return dict(
        PSNR=float(10 * np.log10(float(gt.max()) ** 2 / mse)) if mse else float("inf"),
        DeltaE_ITP=float(720 * np.linalg.norm(itp(gt) - itp(pred), axis=-1).mean()),
    )


def exr(path):
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    x = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if x is None or x.shape != (224, 224, 3) or x.dtype != np.float32:
        raise ValueError("Expected a linear 224 x 224 float RGB image")
    return x[:, :, ::-1]
