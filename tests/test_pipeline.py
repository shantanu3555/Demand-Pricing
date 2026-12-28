import numpy as np
import pandas as pd
import pytest

from src import baselines, config, evaluate
from src.data import clean
from src.features import HISTORY, build_features
from src.synthetic import generate


@pytest.fixture(scope="module")
def cleaned() -> pd.DataFrame:
    tx, products, stores, _ = generate(n_stores=4, products_per_category=1, n_weeks=156, seed=7)
    df, _ = clean(tx, products, stores)
    return df


def test_metrics_known_values():
    m = evaluate.metrics(np.array([10, 0, 30]), np.array([12, 1, 27]))
    assert m["mae"] == pytest.approx(2.0)
    assert m["wmape"] == pytest.approx(6 / 40)
    assert m["bias"] == pytest.approx(0.0)


def test_grid_is_complete_and_gaps_are_not_zero(cleaned):
    for _, s in cleaned.groupby(["store_id", "product_id"]):
        idx = s["week_idx"].to_numpy()
        assert (np.diff(idx) == 1).all(), "every series must have one row per week"
    gaps = cleaned[cleaned["is_observed"] == 0]
    assert len(gaps) > 0
    assert gaps["units"].isna().all(), "missing weeks must stay missing, not become 0 sales"


def test_short_series_are_dropped(cleaned):
    weeks = cleaned[cleaned["is_observed"] == 1].groupby(["store_id", "product_id"]).size()
    assert (weeks >= config.MIN_WEEKS_PER_SERIES).all()


def test_features_do_not_see_the_future(cleaned):
    """Change every sale from week t on: features up to week t must not move."""
    t = 90
    base = build_features(cleaned)
    future = cleaned.copy()
    future.loc[future["week_idx"] >= t, "units"] = 10_000
    changed = build_features(future)

    cols = HISTORY + ["promo_last_week", "discount_last_week", "price_vs_recent"]
    a = base.loc[base["week_idx"] <= t, cols].reset_index(drop=True)
    b = changed.loc[changed["week_idx"] <= t, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_folds_move_forward_and_avoid_holdout(cleaned):
    feats = build_features(cleaned)
    dev, test = evaluate.split_holdout(feats)
    folds = evaluate.walk_forward_folds(dev)
    assert dev["week_idx"].max() < test["week_idx"].min()
    for prev, nxt in zip(folds, folds[1:]):
        assert prev.val_end + 1 == nxt.val_start
    for f in folds:
        assert f.train_end < f.val_start
        assert f.val_end < test["week_idx"].min()


def test_naive_baseline_uses_last_week(cleaned):
    feats = build_features(cleaned)
    rows = feats[feats["units_lag_1"].notna()]
    pred = baselines.LastWeek().fit(rows).predict(rows)
    np.testing.assert_allclose(pred, rows["units_lag_1"].to_numpy())
