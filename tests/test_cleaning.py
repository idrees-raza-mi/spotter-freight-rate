import numpy as np
import pandas as pd

from freight.data import OutlierRule, clean_inputs, drop_training_outliers


def test_negative_zero_and_missing_weight_become_unknown(small_loads):
    frame = small_loads.head(4).copy()
    frame["weight"] = [-47_500.0, 0.0, np.nan, 31_000.0]
    out = clean_inputs(frame)
    assert out["weight"].isna().tolist() == [True, True, True, False]
    assert out["weight"].iloc[3] == 31_000.0


def test_cleaning_never_drops_or_reorders_rows(small_loads):
    frame = small_loads.copy()
    frame.loc[::7, "weight"] = -1.0
    frame.loc[::11, "market_index"] = np.nan
    out = clean_inputs(frame)
    assert len(out) == len(frame)
    assert out["load_id"].tolist() == frame["load_id"].tolist()


def test_missing_market_index_uses_same_day_median():
    frame = pd.DataFrame({
        "pickup": ["A"] * 4, "delivery": ["B"] * 4, "distance": [100.0] * 4, "equipment": ["Dry Van"] * 4,
        "weight": [1.0] * 4, "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-02"]),
        "market_index": [0.9, 1.1, np.nan, np.nan],
    })
    out = clean_inputs(frame, fallback_market_index=0.5)
    assert out["market_index"].iloc[2] == 1.0          # median of the same day
    assert out["market_index"].iloc[3] == 0.5          # nobody else that day -> fallback


def test_outlier_rule_flags_extreme_rates_only(small_loads):
    frame = clean_inputs(small_loads)
    frame.loc[0, "posted_rate"] *= 4        # far too high
    frame.loc[1, "posted_rate"] *= 0.25     # far too low
    frame.loc[2, "posted_rate"] *= 1.10     # a bit high, still normal
    flags = OutlierRule().fit(frame).flag(frame)
    assert flags.iloc[0] and flags.iloc[1]
    assert not flags.iloc[2]
    kept, dropped = drop_training_outliers(frame)
    assert dropped == int(flags.sum())
    assert len(kept) == len(frame) - dropped
