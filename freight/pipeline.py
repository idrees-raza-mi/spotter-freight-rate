"""The steps that train.py runs, one function per step."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import OutlierRule, clean_inputs, drop_training_outliers, load_csv, rate_per_mile
from .features import BaseCurve, log_rpm
from .metrics import all_metrics
from .models import GlobalRpmBaseline, GradientBoostingModel, LaneRpmBaseline


def load_all() -> dict:
    train = clean_inputs(load_csv(config.TRAIN_FILE))
    fallback_mi = float(train["market_index"].median())
    validation = clean_inputs(load_csv(config.VALIDATION_FILE), fallback_market_index=fallback_mi)
    return {"train": train, "validation": validation, "fallback_market_index": fallback_mi}


def make_models() -> list:
    return [
        GlobalRpmBaseline(),
        LaneRpmBaseline(),
        GradientBoostingModel(name="LightGBM model (final)"),
        GradientBoostingModel(use_quote_signal=True, name="LightGBM + quote_signal (rejected)"),
    ]


def _metrics_on(y, pred, mask) -> dict:
    mask = np.asarray(mask, dtype=bool)
    return all_metrics(y[mask], pred[mask]) if mask.any() else {"rows": 0}


def time_split_evaluation(train: pd.DataFrame) -> dict:
    """Train on Jan-Aug, test on Sep-Oct. Same rules as the final run."""
    fit_part = train[train["date"] < config.TEST_START]
    test = train[train["date"] >= config.TEST_START].copy()
    fit_clean, n_dropped = drop_training_outliers(fit_part)
    is_outlier = OutlierRule().fit(fit_part).flag(test).to_numpy()
    seen_lane = test["lane"].isin(set(fit_clean["lane"])).to_numpy()
    y = test["posted_rate"].to_numpy()
    month = test["date"].dt.month.to_numpy()
    clean = ~is_outlier

    result = {
        "fit_rows": int(len(fit_part)),
        "fit_rows_dropped_as_outliers": n_dropped,
        "test_rows": int(len(test)),
        "test_rows_flagged_as_outliers": int(is_outlier.sum()),
        "test_rows_unseen_lane": int((~seen_lane).sum()),
        "models": {},
    }
    predictions = {}
    for model in make_models():
        pred = model.fit(fit_clean).predict(test)
        predictions[model.name] = pred
        result["models"][model.name] = {
            "all_rows": all_metrics(y, pred),
            "clean_rows": _metrics_on(y, pred, clean),
            "seen_lane_clean": _metrics_on(y, pred, clean & seen_lane),
            "unseen_lane_clean": _metrics_on(y, pred, clean & ~seen_lane),
            "september_clean": _metrics_on(y, pred, clean & (month == 9)),
            "october_clean": _metrics_on(y, pred, clean & (month == 10)),
        }
    test["is_outlier"] = is_outlier
    return {"result": result, "test": test, "predictions": predictions}


def cold_start_checks(train: pd.DataFrame, seed: int = config.SEED) -> dict:
    """The real validation has many lanes (and 8 cities) never seen in training.
    The Sep-Oct test has almost none, so we hide some on purpose and measure.
    """
    fit_part = train[train["date"] < config.TEST_START]
    test = train[train["date"] >= config.TEST_START]
    fit_clean, _ = drop_training_outliers(fit_part)
    test = test[~OutlierRule().fit(fit_part).flag(test)]
    rng = np.random.default_rng(seed)
    y = test["posted_rate"].to_numpy()

    lanes = np.array(sorted(fit_clean["lane"].unique()))
    hidden_lanes = set(rng.choice(lanes, size=int(0.15 * len(lanes)), replace=False))
    cities = np.array(sorted(set(fit_clean["pickup"]) | set(fit_clean["delivery"])))
    hidden_cities = set(rng.choice(cities, size=6, replace=False))

    cases = {
        "hidden_lanes_15pct": (
            ~fit_clean["lane"].isin(hidden_lanes),
            test["lane"].isin(hidden_lanes).to_numpy(),
        ),
        "hidden_cities_6": (
            ~(fit_clean["pickup"].isin(hidden_cities) | fit_clean["delivery"].isin(hidden_cities)),
            (test["pickup"].isin(hidden_cities) | test["delivery"].isin(hidden_cities)).to_numpy(),
        ),
    }
    out = {"hidden_cities": sorted(hidden_cities)}
    for case, (keep_mask, test_mask) in cases.items():
        out[case] = {}
        for model in [LaneRpmBaseline(), GradientBoostingModel(name="LightGBM model (final)")]:
            pred = model.fit(fit_clean[keep_mask]).predict(test)
            out[case][model.name] = _metrics_on(y, pred, test_mask)
    return out


def quote_signal_check(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Does quote_signal move with the price? Checked per month.

    corr_with_rate: correlation with the real rate per mile (training only).
    corr_with_typical: correlation with the typical rate per mile for the
    load's distance and equipment. It needs no target, so it also works for
    the validation months.
    """
    clean, _ = drop_training_outliers(train)
    base = BaseCurve().fit(clean, log_rpm(clean))
    rows = []
    for name, frame in [("train", clean), ("validation", validation)]:
        typical = np.exp(base.predict(frame))
        frame = frame.assign(typical=typical, month=frame["date"].dt.month)
        for month, group in frame.groupby("month"):
            row = {
                "month": int(month),
                "set": name,
                "corr_with_typical": round(float(np.corrcoef(group["quote_signal"], group["typical"])[0, 1]), 3),
            }
            if name == "train":
                row["corr_with_rate"] = round(float(np.corrcoef(group["quote_signal"], rate_per_mile(group))[0, 1]), 3)
            rows.append(row)
    return pd.DataFrame(rows)


def data_facts(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Key numbers from exploring the data. Raw files are read again so the
    counts are BEFORE cleaning."""
    raw_train, raw_val = load_csv(config.TRAIN_FILE), load_csv(config.VALIDATION_FILE)
    clean, dropped = drop_training_outliers(train)
    rule = OutlierRule().fit(train)
    is_outlier = rule.flag(train)
    ratio = rate_per_mile(train) / rule.typical_rpm(train)
    rpm = rate_per_mile(clean)
    base = BaseCurve().fit(clean, log_rpm(clean))
    residual = log_rpm(clean) - base.predict(clean)

    quarter_end = {}
    for month in (3, 6, 9):
        in_month = clean["date"].dt.month == month
        day = clean["date"].dt.day
        early = residual[in_month & (day <= 10)].mean()
        late = residual[in_month & (day >= 21)].mean()
        quarter_end[MONTH_NAMES[month]] = round(float(np.exp(late - early) - 1) * 100, 2)

    train_cities = set(raw_train["pickup"]) | set(raw_train["delivery"])
    val_cities = set(raw_val["pickup"]) | set(raw_val["delivery"])
    daily_mi = raw_train.groupby("date")["market_index"].median()
    within_day = (raw_train["market_index"] - raw_train["date"].map(daily_mi)).std()
    coords_per_city = raw_train.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max().max()
    band = pd.cut(clean["distance"], [0, 250, 2500, 10_000], labels=["under 250 mi", "250-2,500 mi", "over 2,500 mi"])
    return {
        "train_rows": int(len(raw_train)),
        "train_dates": [str(raw_train["date"].min().date()), str(raw_train["date"].max().date())],
        "validation_rows": int(len(raw_val)),
        "validation_dates": [str(raw_val["date"].min().date()), str(raw_val["date"].max().date())],
        "corr_rate_distance": round(float(raw_train["posted_rate"].corr(raw_train["distance"])), 3),
        "weight_negative": {"train": int((raw_train["weight"] < 0).sum()), "validation": int((raw_val["weight"] < 0).sum())},
        "weight_missing": {"train": int(raw_train["weight"].isna().sum()), "validation": int(raw_val["weight"].isna().sum())},
        "weight_min": float(raw_train["weight"].min()),
        "market_index_missing": {"train": int(raw_train["market_index"].isna().sum()),
                                 "validation": int(raw_val["market_index"].isna().sum())},
        "market_index_spread_within_day": round(float(within_day), 3),
        "market_index_spread_between_days": round(float(daily_mi.std()), 3),
        "validation_loads_per_december_day_min": int(raw_val[raw_val["date"].dt.month == 12].groupby("date").size().min()),
        "rate_max": float(raw_train["posted_rate"].max()),
        "rate_min": float(raw_train["posted_rate"].min()),
        "outliers_dropped": dropped,
        "outliers_too_high": int((is_outlier & (ratio > 1)).sum()),
        "outliers_too_low": int((is_outlier & (ratio < 1)).sum()),
        "outlier_ratio_range_high": [round(float(ratio[is_outlier & (ratio > 1)].min()), 2), round(float(ratio[is_outlier].max()), 2)],
        "outlier_ratio_range_low": [round(float(ratio[is_outlier].min()), 2), round(float(ratio[is_outlier & (ratio < 1)].max()), 2)],
        "normal_ratio_p01_p99": [round(float(ratio[~is_outlier].quantile(0.01)), 2), round(float(ratio[~is_outlier].quantile(0.99)), 2)],
        "coordinate_pairs_per_city_max": int(coords_per_city),
        "cities_train": len(train_cities),
        "cities_validation": len(val_cities),
        "new_cities": sorted(val_cities - train_cities),
        "median_rpm_by_equipment": rpm.groupby(clean["equipment"]).median().round(2).to_dict(),
        "median_rpm_by_distance": rpm.groupby(band, observed=True).median().round(2).to_dict(),
        "quarter_end_rise_pct": quarter_end,
    }


MONTH_NAMES = {3: "March", 6: "June", 9: "September"}


def december_frame(fallback_mi: float, validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the December inputs and add market_index for each day.

    The chart inputs have no market_index. It is a market-wide daily number,
    and validation.csv has about 200 loads for every December day, so we use
    that day's median. No target is used.
    """
    raw = pd.read_csv(config.DECEMBER_FILE)
    frame = clean_inputs(load_csv(config.DECEMBER_FILE))
    day_median = validation.groupby("date")["market_index"].median()
    frame["market_index"] = frame["date"].map(day_median).fillna(fallback_mi)
    return raw, frame


def fit_final_models(train: pd.DataFrame) -> dict:
    train_clean, n_dropped = drop_training_outliers(train)
    final = GradientBoostingModel(name="LightGBM model (final)").fit(train_clean)
    no_market = GradientBoostingModel(use_market_index=False, name="LightGBM without market_index").fit(train_clean)
    return {"train_clean": train_clean, "dropped": n_dropped, "final": final, "no_market": no_market}


def write_validation_predictions(model, validation: pd.DataFrame) -> pd.DataFrame:
    template = pd.read_csv(config.TEMPLATE_FILE)
    pred = pd.Series(model.predict(validation), index=validation["load_id"].to_numpy())
    out = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": template["load_id"].map(pred).round(2)})
    if len(out) != len(template) or out["predicted_rate"].isna().any() or (out["predicted_rate"] <= 0).any():
        raise RuntimeError("validation predictions are incomplete or not positive")
    out.to_csv(config.PREDICTIONS_FILE, index=False)
    return out


def write_december_predictions(model, raw: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["predicted_rate"] = np.round(model.predict(frame), 2)
    if (out["predicted_rate"] <= 0).any():
        raise RuntimeError("December predictions must be positive")
    out.to_csv(config.DECEMBER_FILE, index=False)
    return out
