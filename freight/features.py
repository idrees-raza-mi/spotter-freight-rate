"""Turn cleaned rows into model features.

The model predicts log(rate per mile). The final rate is
exp(prediction) * distance, so it is always positive.

Lane and city "premiums" are target encodings: how much more (or less) a lane
pays per mile than a typical load with the same distance and equipment.
- For training rows they are computed out-of-fold (5 folds), so a row never
  sees its own price.
- For new rows (test, validation, December) they use all training rows.
- A lane or city never seen in training gets premium 0 (= typical), so the
  model falls back to distance, equipment and the market.

Date features: `quarter` (the price level of the quarter) and
`days_to_quarter_end` (prices climb in the last weeks of every quarter).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config

CALENDAR_FEATURES = ["quarter", "days_to_quarter_end"]
ENCODED_KEYS = {"lane": "lane", "pickup": "pickup", "delivery": "delivery"}


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return pd.DataFrame(
        {
            "quarter": dates.dt.quarter,
            "days_to_quarter_end": (quarter_end - dates.dt.normalize()).dt.days,
        },
        index=dates.index,
    )


def log_rpm(frame: pd.DataFrame) -> pd.Series:
    return np.log(frame["posted_rate"] / frame["distance"])


class BaseCurve:
    """Straight-line fit: log(rate per mile) ~ log(distance) + equipment.

    Only 4 numbers. It is the "typical price" used to measure lane premiums.
    """

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        columns = [np.ones(len(frame)), np.log(frame["distance"].to_numpy())]
        for equipment in config.EQUIPMENT_TYPES[1:]:
            columns.append((frame["equipment"] == equipment).to_numpy(dtype=float))
        return np.column_stack(columns)

    def fit(self, frame: pd.DataFrame, target: pd.Series) -> "BaseCurve":
        self.coef_, *_ = np.linalg.lstsq(self._design(frame), target.to_numpy(), rcond=None)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self._design(frame) @ self.coef_


class TargetEncoder:
    """Smoothed mean of a residual per key: sum / (count + smoothing).

    Few loads -> pulled towards 0. Unseen key -> exactly 0 (typical).
    """

    def __init__(self, smoothing: float = config.ENCODING_SMOOTHING):
        self.smoothing = smoothing

    def fit(self, keys: pd.Series, residual: pd.Series) -> "TargetEncoder":
        stats = pd.DataFrame({"key": keys.to_numpy(), "r": residual.to_numpy()}).groupby("key")["r"].agg(["sum", "count"])
        self.premium_ = stats["sum"] / (stats["count"] + self.smoothing)
        return self

    def transform(self, keys: pd.Series) -> np.ndarray:
        return keys.map(self.premium_).fillna(0.0).to_numpy(dtype=float)


def out_of_fold_encoding(keys: pd.Series, residual: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    """Encode training rows so that no row uses its own target."""
    premium = np.zeros(len(keys))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, enc_idx in folds.split(keys):
        encoder = TargetEncoder().fit(keys.iloc[fit_idx], residual.iloc[fit_idx])
        premium[enc_idx] = encoder.transform(keys.iloc[enc_idx])
    return premium


class FeatureBuilder:
    def __init__(self, use_market_index: bool = True, use_quote_signal: bool = False, seed: int = config.SEED):
        self.use_market_index = use_market_index
        self.use_quote_signal = use_quote_signal
        self.seed = seed

    @property
    def feature_names(self) -> list[str]:
        names = ["log_distance", "equipment", "weight"]
        if self.use_market_index:
            names.append("market_index")
        if self.use_quote_signal:
            names.append("quote_signal")
        names += CALENDAR_FEATURES
        names += ["lane_premium", "pickup_premium", "delivery_premium"]
        return names

    def _base_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        out["log_distance"] = np.log(frame["distance"])
        out["equipment"] = pd.Categorical(frame["equipment"], categories=config.EQUIPMENT_TYPES)
        out["weight"] = frame["weight"]
        if self.use_market_index:
            out["market_index"] = frame["market_index"]
        if self.use_quote_signal:
            out["quote_signal"] = frame["quote_signal"]
        out = out.join(calendar_features(frame["date"]))
        return out

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        target = log_rpm(train)
        self.base_ = BaseCurve().fit(train, target)
        residual = target - self.base_.predict(train)
        out = self._base_columns(train)
        self.encoders_ = {}
        for name, column in ENCODED_KEYS.items():
            self.encoders_[name] = TargetEncoder().fit(train[column], residual)
            out[f"{name}_premium"] = out_of_fold_encoding(train[column], residual, config.ENCODING_FOLDS, self.seed)
        return out[self.feature_names]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = self._base_columns(frame)
        for name, column in ENCODED_KEYS.items():
            out[f"{name}_premium"] = self.encoders_[name].transform(frame[column])
        return out[self.feature_names]
