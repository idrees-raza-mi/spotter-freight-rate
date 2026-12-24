import numpy as np
import pandas as pd

from freight.data import clean_inputs
from freight.features import FeatureBuilder, TargetEncoder, calendar_features, out_of_fold_encoding


def test_out_of_fold_encoding_never_uses_the_rows_own_target():
    keys = pd.Series(["x"] * 50 + ["y"] * 50)
    residual = pd.Series(np.zeros(100))
    before = out_of_fold_encoding(keys, residual, n_splits=5, seed=1)
    changed = residual.copy()
    changed.iloc[3] = 100.0                      # change one row's target a lot
    after = out_of_fold_encoding(keys, changed, n_splits=5, seed=1)
    assert after[3] == before[3]                 # its own encoding does not move
    assert not np.allclose(after, before)        # other rows in other folds do see it


def test_unseen_key_gets_neutral_premium():
    encoder = TargetEncoder(smoothing=5).fit(pd.Series(["a", "a", "b"]), pd.Series([0.1, 0.1, -0.2]))
    premium = encoder.transform(pd.Series(["a", "new"]))
    assert premium[1] == 0.0
    assert np.isclose(premium[0], 0.2 / (2 + 5))     # shrunk towards 0


def test_training_features_differ_from_full_fit_features(small_loads):
    """Training rows get out-of-fold premiums, new rows get full-data premiums."""
    train = clean_inputs(small_loads)
    builder = FeatureBuilder()
    oof = builder.fit_transform(train)
    full = builder.transform(train)
    assert not np.allclose(oof["lane_premium"], full["lane_premium"])
    assert list(oof.columns) == builder.feature_names


def test_quote_signal_is_not_a_feature_by_default():
    assert "quote_signal" not in FeatureBuilder().feature_names
    assert "pickup_lat" not in FeatureBuilder().feature_names


def test_days_to_quarter_end():
    cal = calendar_features(pd.Series(pd.to_datetime(["2025-12-31", "2025-12-01", "2025-10-01", "2025-03-31"])))
    assert cal["days_to_quarter_end"].tolist() == [0, 30, 91, 0]
    assert cal["quarter"].tolist() == [4, 4, 4, 1]
