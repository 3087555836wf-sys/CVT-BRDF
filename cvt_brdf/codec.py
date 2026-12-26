"""Measured-table I/O and the deterministic evaluation path."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from .model import VAE

EXPECTED = {
    7: "136a9a6c607282cbcc47a65b06da426ca5f4a07b2a794ffd4aebeb38e04eb7ff",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_binary(path):
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(12), dtype="<i4")
        if header.tolist() != [90, 90, 180]:
            raise ValueError(f"Bad MERL header: {path}")
        a = np.frombuffer(f.read(), dtype="<f8")
    if a.size != 3 * 90 * 90 * 180 or not np.isfinite(a).all():
        raise ValueError(f"Invalid MERL payload: {path}")
    return (
        torch.from_numpy(a.copy())
        .float()
        .reshape(3, 90, 90, 180)
        .permute(0, 3, 2, 1)
        .contiguous()
    )


def write_binary(path, x):
    path = Path(path)
    x = x.detach().cpu()
    if (
        tuple(x.shape) != (3, 180, 90, 90)
        or not torch.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Invalid reconstructed tensor")
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(np.array([90, 90, 180], dtype="<i4").tobytes())
        f.write(x.permute(0, 3, 2, 1).contiguous().numpy().astype("<f8").tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class DeterministicMu(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def encode(self, raw):
        # Base VAE.forward samples even in eval mode; deliberately do not call it.
        mu, _ = self.base.encoder(torch.log1p(raw + 1e-6))
        return mu

    def decode(self, mu):
        return torch.relu(torch.expm1(self.base.decoder(mu)) - 1e-6)

    def forward(self, raw):
        mu = self.encode(raw)
        return self.decode(mu), mu


def load_model(path, d=7, device="cpu", *, local=False):
    if not local and sha(path) != EXPECTED[d]:
        raise ValueError("Not the frozen checkpoint for this dimension")
    base = VAE(latent_dim=d)
    state = torch.load(path, map_location="cpu", weights_only=True)
    base.load_state_dict(state, strict=True)
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Nonfinite checkpoint")
    torch.manual_seed(2025)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return DeterministicMu(base.to(device)).eval()
