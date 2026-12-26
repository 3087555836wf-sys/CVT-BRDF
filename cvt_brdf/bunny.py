"""Run the seven frozen bunny pairs using licensed external assets."""

import argparse
import json
from pathlib import Path

import numpy as np

from .codec import write_binary
from .data import CONFIG, materials
from .experiment import save_csv
from .render import exr, image_metrics, render


def main():
    p = argparse.ArgumentParser()
    for field in ("exe", "mesh", "light", "dataset", "predictions", "out"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    results = []
    chosen = set(json.loads((CONFIG / "bunny.json").read_text()))
    if len(chosen) != 7:
        raise ValueError("Expected seven predeclared materials")
    for n, gt in materials(a.dataset):
        if n not in chosen:
            continue
        invalid = (gt == -1).all(0)
        gt[:, invalid] = 0
        write_binary(a.out / f"{n}-gt.binary", gt)
        for label, src in [
            ("gt", a.out / f"{n}-gt.binary"),
            ("cvt", a.predictions / (n + ".binary")),
        ]:
            render(
                a.exe,
                CONFIG / "bunny.xml",
                src,
                a.out / f"{n}-{label}.exr",
                a.mesh,
                a.light,
            )
        results.append(
            dict(
                material=n,
                **image_metrics(
                    exr(a.out / f"{n}-gt.exr"), exr(a.out / f"{n}-cvt.exr")
                ),
            )
        )
    if {r["material"] for r in results} != chosen:
        raise ValueError("Incomplete material coverage")
    save_csv(a.out / "pairs.csv", results)
    print({k: float(np.mean([r[k] for r in results])) for k in ("PSNR", "DeltaE_ITP")})


if __name__ == "__main__":
    main()
