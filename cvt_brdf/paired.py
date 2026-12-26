"""Compute scores from matched summaries; never assign 100 to a lone result."""

import argparse
from pathlib import Path

from .channel import LEVELS
from .experiment import save_csv
from .tables import read


def paired(summaries, kind):
    count = 745 if kind == "bg" else 755
    keys = ["", *map(str, LEVELS)]
    blocks = {}
    for name, path in summaries.items():
        rows = read(path)
        block = {r["jsr"]: r for r in rows}
        if len(rows) != 5 or set(block) != set(keys):
            raise ValueError(f"Expected five unique conditions for {name}")
        for key, r in block.items():
            if (
                r["kind"] != (kind if key else "background")
                or int(r["pairs"]) != count
                or int(r["materials"]) != 151
                or not 0 < float(r["RMS_LogE"]) < float("inf")
            ):
                raise ValueError(f"Population, condition or error mismatch for {name}")
        blocks[name] = block
    for key in keys:
        best = min(float(b[key]["RMS_LogE"]) for b in blocks.values())
        for name, b in blocks.items():
            base = float(b[""]["RMS_LogE"])
            error = float(b[key]["RMS_LogE"])
            yield dict(
                method=name,
                kind=kind,
                jsr=key or "background",
                pairs=count,
                RMS_LogE=error,
                increase_pct=100 * (error - base) / base,
                score_pct=100 * best / error if key else "",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Use only summaries sharing the same frozen keys and measurement protocol."
    )
    p.add_argument("kind", choices=["gaussian", "bg"])
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", help="label=path/to/summary.csv")
    args = p.parse_args()
    files = {
        label: Path(path) for label, path in (s.split("=", 1) for s in args.sources)
    }
    if len(files) != len(args.sources) or len(files) < 2:
        p.error("Supply at least two unique method names")
    save_csv(args.out, list(paired(files, args.kind)))
