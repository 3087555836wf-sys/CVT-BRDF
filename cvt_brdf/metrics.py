"""BRDF metrics use stored table units, not display RGB."""

import numpy as np


def errors(pred, gt):
    if (
        gt.shape != pred.shape
        or not np.isfinite(gt).all()
        or not np.isfinite(pred).all()
        or (pred < 0).any()
    ):
        raise ValueError("Invalid reconstruction or reference")
    diff = pred - gt
    mse = np.mean(diff**2)
    return dict(
        RMS_LogE=float(
            np.sqrt(np.mean((np.log(pred + 0.001) - np.log(gt + 0.001)) ** 2))
        ),
        MAE=float(np.abs(diff).mean()),
        MSE=float(mse),
        RMSE=float(np.sqrt(mse)),
    )


def full(pred, gt):
    valid = (gt >= 0).all(0)
    if not valid.any():
        raise ValueError("Empty GT domain")
    return errors(pred[:, valid].astype(float), gt[:, valid].astype(float))
