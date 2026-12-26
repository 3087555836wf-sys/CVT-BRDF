"""The two collections share the experiment's MERL-grid binary layout."""

import csv
from pathlib import Path

from .codec import read_binary, sha

CONFIG = Path(__file__).parent / "configs"


def materials(root):
    with (CONFIG / "materials.csv").open(encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    if len(items) != 151 or len(set(i["material"] for i in items)) != 151:
        raise ValueError("Expected the frozen 151 unique names")
    for item in items:
        n = item["material"]
        p = Path(root) / item["source"] / (n + ".binary")
        if sha(p) != item["sha256"]:
            raise ValueError(f"Input identity mismatch: {n}")
        yield n, read_binary(p)
