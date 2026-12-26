"""Check the archived received code digests. Do not load any control-plane data."""

import argparse
import csv
from pathlib import Path

from .channel import LEVELS, SEEDS
from .data import CONFIG


def check(folder, reference):
    with (CONFIG / "materials.csv").open(encoding="utf-8-sig") as f:
        names = {r["material"] for r in csv.DictReader(f)}
    conditions = (
        [("background", "")] + [("gaussian", str(v)) for v in LEVELS] + [("bg", "-30")]
    )
    expected = {
        (n, str(s), k, level) for n in names for s in SEEDS for k, level in conditions
    }
    hashes = {}
    with reference.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (r["material"], r["seed"], r["kind"], r["jsr"])
            if key in hashes or len(bytes.fromhex(r["received_code_sha256"])) != 32:
                raise ValueError("Duplicate or malformed receipt")
            hashes[key] = r["received_code_sha256"]
    if set(hashes) != expected:
        raise ValueError("Wrong reference population")
    seen = set()
    with folder.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "bg" and r["jsr"] != "-30":
                continue
            key = (r["material"], r["seed"], r["kind"], r["jsr"])
            if key in seen or hashes.get(key) != r["received_code_sha256"]:
                raise ValueError(f"Unmatched input: {key}")
            seen.add(key)
    if seen != expected:
        raise ValueError("Missing channel inputs")
    return len(seen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("records", type=Path)
    p.add_argument(
        "--reference", type=Path, default=Path("results/received_sha256.csv")
    )
    a = p.parse_args()
    print(
        check(a.records, a.reference),
        "matched CVT7 receiver inputs; not an output quality test.",
    )
