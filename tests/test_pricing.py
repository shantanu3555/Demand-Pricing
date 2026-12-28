import numpy as np
import pandas as pd
import pytest

from src.elasticity import shrink
from src.pricing import Rules, backtest, optimal_price, optimal_price_numeric

RULES = Rules(cost_ratio=0.65, min_margin=0.10, max_change=0.20)


@pytest.mark.parametrize("beta", [-2.2, -2.5, -3.0, -4.0, -6.0])
def test_closed_form_matches_numeric_optimizer(beta):
    base = 4.0
    cost = RULES.cost_ratio * base
    lo, hi = RULES.bounds(base)
    closed, _ = optimal_price(base, beta, usable=True, rules=RULES)
    numeric = optimal_price_numeric(lambda p: 100 * (p / base) ** beta, cost, lo, hi)
    assert closed == pytest.approx(numeric, rel=1e-4)


@pytest.mark.parametrize("beta", [-0.3, -0.9, -1.5, -2.0, -3.0, -8.0])
def test_price_always_respects_the_rules(beta):
    base = 3.0
    lo, hi = RULES.bounds(base)
    price, _ = optimal_price(base, beta, usable=True, rules=RULES)
    assert lo - 1e-9 <= price <= hi + 1e-9
    assert price >= RULES.cost_ratio * base * (1 + RULES.min_margin)


def test_inelastic_demand_goes_to_the_cap_and_unclear_effects_keep_price():
    assert optimal_price(5.0, -0.5, usable=True, rules=RULES)[0] == pytest.approx(6.0)
    assert optimal_price(5.0, -2.5, usable=False, rules=RULES)[0] == 5.0


def test_shrinkage_pulls_noisy_estimates_more():
    """Product 4 has an extreme but very noisy estimate: it should move toward the category."""
    est = pd.DataFrame({
        "product_id": [1, 2, 3, 4], "category": ["A"] * 4,
        "beta_raw": [-1.0, -3.0, -2.0, -4.0], "se_raw": [0.05, 0.05, 0.05, 1.0],
    })
    out = shrink(est).set_index("product_id")
    assert abs(out.loc[1, "beta"] - (-1.0)) < 0.05          # precise: barely moves
    assert abs(out.loc[4, "beta"] - (-4.0)) > 0.5           # noisy: pulled in
    assert out.loc[4, "beta"] > -4.0                        # ...toward the mean, not away
    assert out.loc[4, "weight"] < out.loc[1, "weight"]


def test_backtest_no_change_means_no_profit_change():
    rows = pd.DataFrame({"product_id": [1, 1], "category": ["A", "A"], "units": [10, 12],
                         "price": [2.0, 2.0], "base_price": [2.0, 2.0]})
    rec = pd.DataFrame({"product_id": [1], "beta": [-2.0], "ci_low": [-2.5], "ci_high": [-1.5],
                        "price_change": [0.0]})
    bt = backtest(rows, rec, RULES)
    np.testing.assert_allclose(bt["new_profit"], bt["profit"])
