import numpy as np

from freight.data import clean_inputs
from freight.models import GlobalRpmBaseline, GradientBoostingModel, LaneRpmBaseline


def test_models_give_positive_predictions_for_every_row(small_loads):
    data = clean_inputs(small_loads)
    train, new = data.iloc[:500], data.iloc[500:].copy()
    new.loc[new.index[:5], "pickup"] = "NEVER-SEEN-CITY"
    new.loc[new.index[:5], "lane"] = "NEVER-SEEN-CITY -> A"
    for model in [GlobalRpmBaseline(), LaneRpmBaseline(), GradientBoostingModel(params={"n_estimators": 50})]:
        pred = model.fit(train).predict(new)
        assert len(pred) == len(new)
        assert np.isfinite(pred).all() and (pred > 0).all()


def test_model_is_reproducible(small_loads):
    data = clean_inputs(small_loads)
    a = GradientBoostingModel(params={"n_estimators": 50}).fit(data).predict(data)
    b = GradientBoostingModel(params={"n_estimators": 50}).fit(data).predict(data)
    assert np.array_equal(a, b)


def test_model_works_without_market_index(small_loads):
    data = clean_inputs(small_loads)
    model = GradientBoostingModel(use_market_index=False, params={"n_estimators": 50}).fit(data)
    pred = model.predict(data.drop(columns=["market_index"]))
    assert (pred > 0).all()
