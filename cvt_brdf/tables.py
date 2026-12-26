"""Rebuild both manuscript tables from anonymized historical numeric extracts."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .channel import LEVELS, SEEDS
from .data import CONFIG

METHODS = ["CVT7", "Deep7", "NP7", "SN7", "Hyper7", "Additive7", "Fre7"]
INTERFERENCE = ["CVT7", "SN7", "Additive7"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(rows, target):
    if len(rows) != len(target) or set(rows) != target:
        raise ValueError("Duplicate or missing items")


def rebuild(folder):
    materials = {r["material"] for r in read(CONFIG / "materials.csv")}
    images = set(json.loads((CONFIG / "bunny.json").read_text()))
    pairs = {(m, s) for m in materials for s in SEEDS}
    bg = {(r["material"], int(r["seed"])) for r in read(CONFIG / "bg745.csv")}
    if len(materials) != 151 or len(images) != 7 or len(bg) != 745 or not bg <= pairs:
        raise ValueError("Unexpected evaluation population")

    first = []
    quality = read(folder / "quality.csv")
    storage = read(folder / "storage.csv")
    historical = read(folder / "archived_means.csv")
    check([r["method"] for r in storage], set(METHODS))
    check([r["method"] for r in historical], {"Additive7", "Fre7"})
    for method in METHODS:
        row = next(r for r in storage if r["method"] == method)
        out = dict(method=method, MB=int(row["shared_deploy_bytes"]) / 1e6)
        for fields, domain in [
            (("RMS_LogE", "MAE", "MSE", "RMSE"), materials),
            (("PSNR", "DeltaE_ITP"), images),
        ]:
            records = [r for r in quality if r["method"] == method and r[fields[0]]]
            if domain == materials and method in ("Additive7", "Fre7"):
                if records:
                    raise ValueError("Do not mix preliminary and final baselines")
                ref = next(r for r in historical if r["method"] == method)
                if int(ref["valid"]) != 151:
                    raise ValueError("Invalid archived denominator")
                out.update({k: float(ref[k]) for k in fields})
            else:
                check([r["material"] for r in records], domain)
                out.update({k: mean(float(r[k]) for r in records) for k in fields})
        out["MSE_1e8"] = out.pop("MSE") / 1e8
        first.append(out)

    second = []
    rows = read(folder / "channel.csv")
    for kind in ("gaussian", "bg"):
        for db in ("background", *map(str, LEVELS)):
            group = []
            for method in INTERFERENCE:
                records = [
                    r
                    for r in rows
                    if (r["kind"], r["level"], r["method"]) == (kind, db, method)
                ]
                target = bg if kind == "bg" else pairs
                if kind == "bg" and db in ("-20", "-10", "0"):
                    # Archive granularity: seed means per material, not individual seed values.
                    target = {(m, 0) for m in materials}
                check([(r["material"], int(r["seed"] or 0)) for r in records], target)
                values = defaultdict(list)
                for r in records:
                    values[r["material"]].append(float(r["RMS_LogE"]))
                group.append(
                    dict(
                        method=method,
                        channel=kind,
                        jsr=db,
                        error=mean(mean(v) for v in values.values()),
                    )
                )
            best = min(r["error"] for r in group)
            for row in group:
                row["score_pct"] = (
                    None if db == "background" else 100 * best / row["error"]
                )
            second.extend(group)
    return first, second


if __name__ == "__main__":
    import sys

    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    print(
        json.dumps(
            dict(zip(("table1", "table2"), rebuild(base))), indent=2, allow_nan=False
        )
    )
