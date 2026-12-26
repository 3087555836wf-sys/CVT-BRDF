"""Paired complex channel simulation. No normalization of individual packets."""

import hashlib
import json
import math

import numpy as np

NAMESPACE = "GAUSSIAN_NATIVE_COMPACT_AFFINE_V1_20261023"
SEEDS = range(2026, 2031)
LEVELS = (-30, -20, -10, 0)
GAIN = {7: 0.7797974731947055}


def rng(text):
    return np.random.Generator(
        np.random.Philox(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))
    )


def angles(name, gt):
    valid = np.flatnonzero(np.isfinite(gt).all(0) & (gt >= 0).all(0))
    return np.sort(rng("E4:20261023:" + name).choice(valid, 8192, replace=False))


def calibrate(codes, names):
    dev = np.stack([codes[n] for n in names]).astype(np.float64)
    k = (dev.shape[1] + 1) // 2
    center = dev.mean(0)
    scale = np.maximum(dev.std(0), 1e-6)
    c = float(np.sqrt(np.mean(np.sum(((dev - center) / scale) ** 2, axis=1)) / k))
    if not np.isfinite(c) or c <= 0:
        raise ValueError("Invalid calibration")
    return center, scale, c


def transmit(code, cal, name, seed, kind, db):
    center, scale, c = cal
    d = code.size
    k = (d + 1) // 2
    gain = GAIN[d]
    x = (
        np.pad((code.astype(float) - center) / scale / c, (0, 2 * k - d)).reshape(k, 2)
        * gain
    )

    def draw(stream):
        key = json.dumps([seed, name, stream, NAMESPACE])
        return rng(key).normal(size=(k, 2)) / np.sqrt(2)

    noise = draw("background") * math.sqrt(0.001)
    g = draw("jamming")
    mask = None
    if kind == "background":
        jammer = np.zeros_like(g)
    elif kind == "gaussian" and db in LEVELS:
        jammer = g * math.sqrt(10 ** (db / 10))
    elif kind == "bg" and db in LEVELS:
        digest = hashlib.sha256(
            f"BG_IMPULSE_MASK_V1|{seed}|{name}|{k}".encode()
        ).digest()
        mask = (
            np.random.Generator(
                np.random.Philox(int.from_bytes(digest[:16], "little"))
            ).random(k)
            < 0.2
        )
        jammer = mask[:, None] * g * math.sqrt(10 ** (db / 10) / 0.2)
    else:
        raise ValueError("Unknown channel condition")
    received = ((x + noise + jammer).ravel()[:d] / gain * c * scale + center).astype(
        "<f4"
    )
    return received, mask
