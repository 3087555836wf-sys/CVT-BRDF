"""Validate input identity, paired directions and channel outputs without decoding."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .channel import LEVELS, SEEDS, angles, calibrate, transmit
from .data import CONFIG, materials


def validate(root):
    records = []
    with (CONFIG / "materials.csv").open() as f:
        expected = {r["material"]: r["sha256"] for r in csv.DictReader(f)}
    for name, table in materials(root):
        gt = table.numpy().reshape(3, -1)
        idx = angles(name, gt)
        records.append(
            dict(
                material=name,
                sha256=expected[name],
                valid=int((gt >= 0).all(0).sum()),
                angle_hash=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
            )
        )
    return records


def verify_updates(folder, d):
    with (CONFIG / "materials.csv").open() as f:
        names = [r["material"] for r in csv.DictReader(f)]
    codes = {}
    for n in names:
        loc = folder / (n + ".f32")
        if loc.stat().st_size != 4 * d:
            raise ValueError(f"Bad length: {n}")
        z = np.fromfile(loc, dtype="<f4")
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite input: {n}")
        codes[n] = z
    cal = calibrate(codes, json.loads((CONFIG / "calibration.json").read_text()))
    for name in names:
        for seed in SEEDS:
            cases = [("background", None)] + [
                (k, db) for k in ("gaussian", "bg") for db in LEVELS
            ]
            for kind, db in cases:
                received, mask = transmit(codes[name], cal, name, seed, kind, db)
                yield dict(
                    material=name,
                    seed=seed,
                    kind=kind,
                    jsr=db,
                    received_code_sha256=hashlib.sha256(received.tobytes()).hexdigest(),
                    impulses="" if mask is None else int(mask.sum()),
                )


if __name__ == "__main__":
    from .experiment import save_csv

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["tables", "codes"])
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--d", type=int, choices=[7], default=7)
    a = p.parse_args()
    records = (
        validate(a.source)
        if a.mode == "tables"
        else list(verify_updates(a.source, a.d))
    )
    save_csv(a.destination, records)
    print("Validated records:", len(records))
