"""Load the CSV files and clean the inputs.

Rules:
- Inputs are cleaned the same way for every file. No row is ever dropped here.
- Negative, zero or missing weight becomes "unknown" (NaN).
- Missing market_index is filled with the median market_index of the other
  loads on the same day. market_index is a market-wide daily number: loads on
  the same day differ by only about 0.025, while days differ by about 0.17.
- Extreme posted rates are flagged only in TRAINING data (see flag_rate_outliers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_csv(path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def lane_key(frame: pd.DataFrame) -> pd.Series:
    return frame["pickup"].astype(str) + " -> " + frame["delivery"].astype(str)


def clean_inputs(frame: pd.DataFrame, fallback_market_index: float | None = None) -> pd.DataFrame:
    """Return a cleaned copy. Same number of rows, same order."""
    out = frame.copy()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out.loc[out["weight"] <= 0, "weight"] = np.nan
    out["lane"] = lane_key(out)

    if "market_index" in out.columns:
        day_median = out.groupby("date")["market_index"].transform("median")
        out["market_index"] = out["market_index"].fillna(day_median)
        if fallback_market_index is not None:
            out["market_index"] = out["market_index"].fillna(fallback_market_index)
    return out


def rate_per_mile(frame: pd.DataFrame) -> pd.Series:
    return frame["posted_rate"] / frame["distance"]


def distance_band(distance: pd.Series) -> pd.Series:
    return pd.cut(distance, config.DISTANCE_BANDS, right=True, labels=False)


class OutlierRule:
    """Flags rows whose rate per mile is far from the typical one.

    "Typical" = median rate per mile for the same distance band and equipment,
    learned from the training rows passed to fit().
    """

    def fit(self, train: pd.DataFrame) -> "OutlierRule":
        key = [distance_band(train["distance"]), train["equipment"]]
        self.medians_ = rate_per_mile(train).groupby(key).median()
        self.global_median_ = float(rate_per_mile(train).median())
        return self

    def typical_rpm(self, frame: pd.DataFrame) -> pd.Series:
        index = pd.MultiIndex.from_arrays([distance_band(frame["distance"]), frame["equipment"]])
        typical = pd.Series(self.medians_.reindex(index).to_numpy(), index=frame.index)
        return typical.fillna(self.global_median_)

    def flag(self, frame: pd.DataFrame) -> pd.Series:
        log_ratio = np.log(rate_per_mile(frame) / self.typical_rpm(frame))
        return log_ratio.abs() > config.OUTLIER_LOG_LIMIT


def drop_training_outliers(train: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Training data only. Returns the kept rows and how many were dropped."""
    is_outlier = OutlierRule().fit(train).flag(train)
    return train.loc[~is_outlier].copy(), int(is_outlier.sum())
