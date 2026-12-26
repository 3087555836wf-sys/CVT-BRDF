"""Build a portable receiver; this is not the historical file-size baseline."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .codec import load_model, sha, write_binary
from .model import Decoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["extract", "restore"])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--d", type=int, choices=[7], default=7)
    p.add_argument("--code", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--local", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use an empty destination")
    if args.action == "extract":
        model = load_model(args.input, args.d, local=args.local)
        torch.save(model.base.decoder.state_dict(), args.output)
        print(sha(args.output))
        return
    if not args.code or sha(args.input) != args.sha256:
        p.error("Specify the code and the verified receiver digest")
    net = Decoder(
        3, args.d, (5, 5, 5), 64, 1, 2, (180, 90, 90), decoder_register_tokens=7
    )
    net.load_state_dict(
        torch.load(args.input, weights_only=True, map_location="cpu"), strict=True
    )
    net.eval()
    if args.code.stat().st_size != 4 * args.d:
        p.error("Expected exactly four bytes per component")
    z = np.fromfile(args.code, dtype="<f4")
    if z.size != args.d or not np.isfinite(z).all():
        p.error("Invalid material code")
    with torch.inference_mode():
        torch.set_num_threads(8)
        y = torch.relu(torch.expm1(net(torch.from_numpy(z[None]))) - 1e-6)
        write_binary(args.output, y[0])


if __name__ == "__main__":
    main()
