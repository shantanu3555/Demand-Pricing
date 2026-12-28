import numpy as np
import pytest

from src import baselines, evaluate
from src.data import clean
from src.features import TARGET, build_features, trainable
from src.models import ALL, LightGBMModel
from src.synthetic import generate


@pytest.fixture(scope="module")
def split():
    tx, products, stores, _ = generate(n_stores=5, products_per_category=2, n_weeks=156, seed=3)
    feats = build_features(clean(tx, products, stores)[0])
    dev, test = evaluate.split_holdout(feats)
    return trainable(dev), trainable(test)


@pytest.mark.parametrize("model_cls", ALL)
def test_models_predict_valid_demand(split, model_cls):
    train, test = split
    pred = model_cls().fit(train).predict(test)
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all() and (pred >= 0).all()


def test_ml_beats_naive_on_promo_heavy_data(split):
    """Synthetic demand depends on price and promos, which the naive forecast can't see."""
    train, test = split
    y = test[TARGET].to_numpy()
    naive = evaluate.metrics(y, baselines.LastWeek().fit(train).predict(test))["wmape"]
    lgbm = evaluate.metrics(y, LightGBMModel(n_estimators=200).fit(train).predict(test))["wmape"]
    assert lgbm < naive * 0.8
