"""Tracking error summaries."""

import numpy as np


def rmse_position(est, truth):
    return float(np.sqrt(np.mean(np.sum((est[:, :2] - truth[:, :2]) ** 2, axis=1))))


def rmse_xy(est, truth):
    out = []
    for d in range(2):
        err = est[:, d] - truth[:, d]
        out.append(float(np.sqrt(np.mean(err ** 2))))
    return out
