"""Recompute the CVT columns from per-material logs, not the printed means."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .channel import LEVELS, SEEDS
from .data import CONFIG


def aggregate(file):
    with open(file, encoding="utf-8-sig") as f:
        values = list(csv.DictReader(f))
    with (CONFIG / "materials.csv").open() as f:
        names = {r["material"] for r in csv.DictReader(f)}
    with (CONFIG / "bg745.csv").open() as f:
        frozen = {(r["material"], int(r["seed"])) for r in csv.DictReader(f)}
    expected = {("quality", "clean"), ("bunny", "clean")}
    expected.update(
        (k, s) for k in ("gaussian", "bg") for s in ["background", *map(str, LEVELS)]
    )
    results = {}
    for key in sorted(expected):
        rows = [r for r in values if (r["experiment"], r["level"]) == key]
        keys = [(r["material"], int(r["seed"] or 0)) for r in rows]
        target = (
            {(m, 0) for m in names}
            if key[0] == "quality"
            else {(m, 0) for m in json.loads((CONFIG / "bunny.json").read_text())}
            if key[0] == "bunny"
            else frozen
            if key[0] == "bg"
            else {(m, s) for m in names for s in SEEDS}
        )
        if (
            key[0] == "bg"
            and key[1] in ("-20", "-10", "0")
            and all(not r["seed"] for r in rows)
        ):
            target = {(m, 0) for m in names}
        if set(keys) != target or len(rows) != len(target):
            raise ValueError(f"Coverage conflict {key}")
        fields = ("PSNR", "DeltaE_ITP") if key[0] == "bunny" else ("RMS_LogE",)
        result = {}
        for field in fields:
            groups = defaultdict(list)
            for r in rows:
                groups[r["material"]].append(float(r[field]))
            result[field] = mean(mean(v) for v in groups.values())
        results["/".join(key)] = result
    if len(values) != sum(
        1 for r in values if (r["experiment"], r["level"]) in expected
    ):
        raise ValueError("Unexpected condition")
    return results


if __name__ == "__main__":
    import sys

    file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/cvt7.csv")
    print(json.dumps(aggregate(file), indent=2))
