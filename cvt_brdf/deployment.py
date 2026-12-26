"""File accounting for the four frozen CVT receiver dependencies."""

import json

from .codec import sha


def cost(package, code):
    cfg = json.loads((package / "config.json").read_text(encoding="utf-8-sig"))
    d = cfg["latent_dim"]
    if d != 7 or cfg["network_file"] != "decoder_state.pt":
        raise ValueError("Unknown deployment format")
    files = ["config.json", "decoder_state.pt", "network_source.py", "receiver.py"]
    sizes = {n: (package / n).stat().st_size for n in files}
    if code.stat().st_size != 4 * d or sha(code) not in {
        r["sha256"] for r in cfg["materials"].values()
    }:
        raise ValueError("Unbound material update")
    shared = sum(sizes.values())
    return dict(
        dependencies=sizes,
        shared_bytes=shared,
        update_bytes=d * 4,
        first_object_bytes=shared + 4 * d,
        full_library_bytes=shared + 151 * 4 * d,
    )
