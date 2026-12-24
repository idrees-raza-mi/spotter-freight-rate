"""Error metrics. Spotter has not told us its metric yet, so we report three."""
from __future__ import annotations

import numpy as np


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def mape(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs(actual - np.asarray(predicted)) / actual) * 100)


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def all_metrics(actual, predicted) -> dict:
    return {
        "rows": int(len(actual)),
        "mae": round(mae(actual, predicted), 2),
        "mape": round(mape(actual, predicted), 2),
        "rmse": round(rmse(actual, predicted), 2),
    }
