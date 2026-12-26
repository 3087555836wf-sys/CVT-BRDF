"""Equal-material aggregation for one setting on a predeclared key set."""

import csv
from statistics import mean

from .channel import LEVELS, SEEDS
from .data import CONFIG


def summarize(records, kind, names):
    if kind not in ("gaussian", "bg") or len(names) != 151 or len(set(names)) != 151:
        raise ValueError("Unknown condition or repeated materials")
    with (CONFIG / "bg745.csv").open() as f:
        frozen = {(r["material"], int(r["seed"])) for r in csv.DictReader(f)}
    universe = {(m, s) for m in names for s in SEEDS}
    if len(universe) != 755 or len(frozen) != 745 or not frozen <= universe:
        raise ValueError("Wrong population")
    used = frozen if kind == "bg" else universe
    results = []
    for condition, level in [("background", None)] + [(kind, v) for v in LEVELS]:
        block = [r for r in records if r["kind"] == condition and r["jsr"] == level]
        keyed = {(r["material"], r["seed"]): r for r in block}
        if len(block) != 755 or set(keyed) != universe:
            raise ValueError("Incomplete or duplicate keys")
        if any(keyed[k]["status"] != "SUCCESS" for k in used):
            raise ValueError("Failure inside frozen set; see records.csv")
        means = [
            mean(keyed[n, s]["RMS_LogE"] for s in SEEDS if (n, s) in used)
            for n in names
        ]
        results.append(
            dict(
                kind=condition,
                jsr=level,
                pairs=len(used),
                materials=len(means),
                RMS_LogE=mean(means),
                failed_all=sum(r["status"] != "SUCCESS" for r in block),
            )
        )
    return results
