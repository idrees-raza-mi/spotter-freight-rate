"""Checks the files that train.py writes, with the official scorer's own rules.

Run `python train.py` first. These tests are skipped if the outputs are missing.
"""
import pandas as pd
import pytest

import score
from freight import config


@pytest.fixture
def predictions():
    if not config.PREDICTIONS_FILE.exists():
        pytest.skip("run python train.py first")
    return pd.read_csv(config.PREDICTIONS_FILE)


@pytest.fixture
def december():
    frame = pd.read_csv(config.DECEMBER_FILE)
    if frame["predicted_rate"].isna().all():
        pytest.skip("run python train.py first")
    return frame


def test_validation_predictions_pass_the_scorer(predictions):
    score.validate_predictions(predictions)          # raises SystemExit on any problem


def test_validation_predictions_match_the_template_order(predictions):
    if not config.TEMPLATE_FILE.exists():
        pytest.skip("put Spotter's data files in data/ first (see README)")
    template = pd.read_csv(config.TEMPLATE_FILE)
    assert predictions["load_id"].tolist() == template["load_id"].tolist()
    assert list(predictions.columns) == ["load_id", "predicted_rate"]


def test_december_predictions_pass_the_scorer(december):
    checked = score.validate_december(december)
    assert len(checked) == 31
    assert (checked["predicted_rate"] > 0).all()
