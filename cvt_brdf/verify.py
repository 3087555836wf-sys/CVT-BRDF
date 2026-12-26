"""Optional check for authorized users who have the private checkpoints."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .codec import load_model, read_binary, sha


@torch.inference_mode()
def check(weights, d, device):
    net = load_model(weights, d, device)
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        gt = torch.linspace(0.0, 3.0, 3 * 180 * 90 * 90).reshape(1, 3, 180, 90, 90)
        gt[:, :, -2:] = -1.0
        code = net.encode(gt.to(device))
        if not torch.equal(code, net.encode(gt.to(device))) or code.shape != (1, d):
            raise ValueError("Unexpected encoding")
        raw = p / "update.f32"
        code.cpu().numpy().astype("<f4").tofile(raw)
        if raw.stat().st_size != d * 4:
            raise ValueError("Invalid representation length")
        full = net.decode(code)[0].cpu()
        if not torch.isfinite(full).all() or (full < 0).any():
            raise ValueError("Invalid full decoder output")
        info = {"d": d, "sha256": sha(weights), "bytes": raw.stat().st_size}
        if device == "cpu":
            decoder = p / "decoder.pt"
            dst = p / "restored.binary"
            cli = [sys.executable, "-B", "-m", "cvt_brdf.receiver"]
            subprocess.run(
                cli + ["extract", str(weights), str(decoder), "--d", str(d)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                cli
                + [
                    "restore",
                    str(decoder),
                    str(dst),
                    "--d",
                    str(d),
                    "--code",
                    str(raw),
                    "--sha256",
                    sha(decoder),
                ],
                check=True,
            )
            reread = read_binary(dst)
            if not torch.equal(full, reread):
                raise ValueError("Separate receiver does not agree with the full path")
            info.update(
                receiver="matched", max_abs_error=float((full - reread).abs().max())
            )
        return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--d", type=int, default=7, choices=[7])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    print(json.dumps(check(args.weights, args.d, args.device)))
