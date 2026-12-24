"""Two simple baselines and one gradient-boosting model.

Every model has fit(train) and predict(frame) -> rate in dollars.
`train` must already be cleaned and have training outliers removed.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import distance_band, rate_per_mile
from .features import FeatureBuilder, log_rpm


class GlobalRpmBaseline:
    """Rate = median rate per mile of all training loads x distance."""

    name = "Baseline 1: one rate per mile x distance"

    def fit(self, train: pd.DataFrame) -> "GlobalRpmBaseline":
        self.rpm_ = float(rate_per_mile(train).median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.rpm_ * frame["distance"].to_numpy()


class LaneRpmBaseline:
    """Rate = lane median rate per mile x distance, with fallbacks.

    1. same lane and equipment, if at least 3 training loads
    2. same lane (any equipment) x equipment factor, if at least 3 loads
    3. same distance band and equipment
    """

    name = "Baseline 2: lane rate per mile x distance"
    min_loads = 3

    def fit(self, train: pd.DataFrame) -> "LaneRpmBaseline":
        rpm = rate_per_mile(train)
        lane_eq = rpm.groupby([train["lane"], train["equipment"]]).agg(["median", "count"])
        self.lane_eq_ = lane_eq.loc[lane_eq["count"] >= self.min_loads, "median"]
        lane = rpm.groupby(train["lane"]).agg(["median", "count"])
        self.lane_ = lane.loc[lane["count"] >= self.min_loads, "median"]
        self.equipment_factor_ = rpm.groupby(train["equipment"]).median() / rpm.median()
        self.band_eq_ = rpm.groupby([distance_band(train["distance"]), train["equipment"]]).median()
        self.global_ = float(rpm.median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        lane_eq_index = pd.MultiIndex.from_arrays([frame["lane"], frame["equipment"]])
        rpm = pd.Series(self.lane_eq_.reindex(lane_eq_index).to_numpy(), index=frame.index)
        lane_rpm = frame["lane"].map(self.lane_) * frame["equipment"].map(self.equipment_factor_)
        rpm = rpm.fillna(lane_rpm)
        band_index = pd.MultiIndex.from_arrays([distance_band(frame["distance"]), frame["equipment"]])
        rpm = rpm.fillna(pd.Series(self.band_eq_.reindex(band_index).to_numpy(), index=frame.index))
        rpm = rpm.fillna(self.global_)
        return rpm.to_numpy() * frame["distance"].to_numpy()


def calendar_constraints(feature_names: list[str], mode: str) -> list[list[int]] | None:
    """LightGBM interaction constraints for the date features.

    "by_equipment": a date feature may only be combined with equipment inside
    one tree. So the quarter-end rise is learned once for all lanes (it can
    differ for Dry Van, Reefer and Flatbed) and can be reused for December.
    "free": no constraint.
    """
    if mode == "free":
        return None
    if mode != "by_equipment":
        raise ValueError(f"unknown calendar mode: {mode}")
    position = {name: i for i, name in enumerate(feature_names)}
    calendar = ["quarter", "days_to_quarter_end"]
    main = [position[n] for n in feature_names if n not in calendar]
    return [
        main,
        [position["quarter"], position["equipment"]],
        [position["days_to_quarter_end"], position["equipment"]],
    ]


class GradientBoostingModel:
    """LightGBM on log(rate per mile). Rate = exp(prediction) x distance."""

    def __init__(self, use_market_index: bool = True, use_quote_signal: bool = False,
                 calendar_mode: str = "by_equipment", params: dict | None = None, name: str | None = None):
        self.use_market_index = use_market_index
        self.use_quote_signal = use_quote_signal
        self.calendar_mode = calendar_mode
        self.params = dict(config.LGBM_PARAMS, **(params or {}))
        self.name = name or "LightGBM model"

    def _target(self, train: pd.DataFrame) -> np.ndarray:
        return log_rpm(train).to_numpy()

    def _offset(self, frame: pd.DataFrame) -> np.ndarray:
        """Added to the tree output in log space. Zero here; experiments.py overrides it."""
        return np.zeros(len(frame))

    def fit(self, train: pd.DataFrame) -> "GradientBoostingModel":
        self.features_ = FeatureBuilder(self.use_market_index, self.use_quote_signal)
        X = self.features_.fit_transform(train)
        params = dict(self.params)
        constraints = calendar_constraints(self.features_.feature_names, self.calendar_mode)
        if constraints is not None:
            params["interaction_constraints"] = constraints
        self.model_ = lgb.LGBMRegressor(**params)
        self.model_.fit(X, self._target(train))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = self.features_.transform(frame)
        log_pred = self.model_.predict(X) + self._offset(frame)
        return np.exp(log_pred) * frame["distance"].to_numpy()

    def feature_importance(self) -> pd.Series:
        gain = self.model_.booster_.feature_importance(importance_type="gain")
        series = pd.Series(gain, index=self.features_.feature_names)
        return (series / series.sum()).sort_values(ascending=False)
