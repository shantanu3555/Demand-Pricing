import numpy as np
import pandas as pd
import pytest

from src import config, dashboard
from src.pricing import Rules

PRODUCT = pd.Series({"base_price": 4.0, "beta": -2.0, "ci_low": -2.4, "ci_high": -1.6})


def test_todays_price_changes_nothing():
    effect = dashboard.simulate(4.0, 4.0, -2.0, 0.65)
    assert all(v == pytest.approx(0) for v in effect.values())


def test_simulate_matches_hand_calculation():
    # +10% price, elasticity -2: units 1/1.21; margin per unit goes from 1.40 to 1.80
    effect = dashboard.simulate(4.4, 4.0, -2.0, 0.65)
    assert effect["units"] == pytest.approx(1 / 1.21 - 1)
    assert effect["revenue"] == pytest.approx(1.1 / 1.21 - 1)
    assert effect["profit"] == pytest.approx(1.8 / 1.4 / 1.21 - 1)


def test_range_contains_the_estimate_for_rises_and_cuts():
    curve = dashboard.profit_curve(PRODUCT, 0.65)
    assert (curve["low"] <= curve["profit"] + 1e-12).all()
    assert (curve["high"] >= curve["profit"] - 1e-12).all()


def test_default_settings_reproduce_the_saved_recommendations():
    recs = dashboard.recommendations(dashboard.load_products(), Rules())
    np.testing.assert_allclose(recs["new_price"], recs["recommended_price"])


@pytest.mark.parametrize("cost_ratio", [0.5, 0.65, 0.8])
@pytest.mark.parametrize("max_change", [0.05, 0.2])
def test_recommendation_is_the_best_allowed_price(cost_ratio, max_change):
    rules = Rules(cost_ratio=cost_ratio, max_change=max_change)
    for _, p in dashboard.recommendations(dashboard.load_products(), rules).iterrows():
        lo, hi = rules.bounds(p["base_price"])
        grid = dashboard.simulate(np.linspace(lo, hi, 200), p["base_price"], p["beta"], cost_ratio)["profit"]
        assert lo - 1e-9 <= p["new_price"] <= hi + 1e-9
        assert p["profit"] >= grid.max() - 1e-9


def test_every_product_has_a_forecast():
    assert set(dashboard.load_products()["product_id"]) <= set(dashboard.load_forecasts()["product_id"])


def test_app_runs_for_every_category_and_after_changing_inputs():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    for category in app.sidebar.selectbox[0].options:
        app.sidebar.selectbox[0].select(category).run()
        assert not app.exception
    app.sidebar.slider[0].set_value(80).run()
    app.sidebar.slider[1].set_value(5).run()
    assert not app.exception
    price = app.main.slider[0]
    price.set_value(price.min).run()
    assert not app.exception
    assert app.warning  # far outside the +/-5% rule
