"""Synthetic I/O and inference smoke test. Does not train or use measured data."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from .channel import calibrate, transmit
from .codec import VAE, DeterministicMu, read_binary, write_binary
from .metrics import full


@torch.inference_mode()
def main():
    torch.manual_seed(2025)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        x = torch.full((3, 180, 90, 90), 0.25)
        write_binary(root / "sample.binary", x)
        x = read_binary(root / "sample.binary")
        d = 7
        model = DeterministicMu(VAE(latent_dim=d)).eval()
        state = root / f"d{d}.pt"
        torch.save(model.base.state_dict(), state)
        model.base.load_state_dict(
            torch.load(state, map_location="cpu", weights_only=True), strict=True
        )
        code = model.encode(x[None])[0].numpy()
        if not torch.equal(model.encode(x[None])[0], torch.from_numpy(code)):
            raise ArithmeticError("Non-repeatable code")
        code.astype("<f4").tofile(root / "update.f32")
        received = np.fromfile(root / "update.f32", dtype="<f4")
        assert received.nbytes == 4 * d and np.array_equal(code, received)
        # Artificial calibration only for a standalone executable example.
        codes = {str(i): code + i * 0.002 for i in range(20)}
        cal = calibrate(codes, list(codes))
        for kind in ["clean", "gaussian", "bg"]:
            z = (
                received
                if kind == "clean"
                else transmit(received, cal, "example", 2026, kind, -10)[0]
            )
            y = model.decode(torch.from_numpy(z[None]))[0]
            write_binary(root / "restored.binary", y)
            assert torch.equal(y, read_binary(root / "restored.binary"))
            print(
                "Synthetic, not paper data:",
                d,
                kind,
                received.nbytes,
                "bytes",
                full(y.numpy(), x.numpy()),
            )


if __name__ == "__main__":
    main()
