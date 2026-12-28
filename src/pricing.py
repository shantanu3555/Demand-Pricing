"""Profit-maximizing regular prices, within business rules, plus a backtest.

With constant elasticity beta, demand at price p is  q(p) = q0 * (p / p0) ** beta
and profit is (p - cost) * q(p). Setting the derivative to zero gives the
classic markup rule:

    p* = cost * beta / (1 + beta)          (only when beta < -1)

If demand is inelastic (-1 <= beta < 0), every price rise increases profit,
so the model would push the price up forever. That is a sign the model must
not be trusted far from the prices it has seen, which is exactly what the
guardrails are for:

    price >= cost * (1 + MIN_MARGIN)          never sell below a minimum margin
    price within +/- MAX_PRICE_CHANGE of the regular price

A numeric optimizer (scipy) gives the same answer and works for any demand
curve, not just constant elasticity; the tests check the two agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import config


@dataclass(frozen=True)
class Rules:
    cost_ratio: float = config.COST_RATIO
    min_margin: float = config.MIN_MARGIN
    max_change: float = config.MAX_PRICE_CHANGE

    def bounds(self, base_price: float) -> tuple[float, float]:
        cost = self.cost_ratio * base_price
        lo = max(cost * (1 + self.min_margin), base_price * (1 - self.max_change))
        hi = base_price * (1 + self.max_change)
        return lo, hi


def optimal_price(base_price: float, beta: float, usable: bool, rules: Rules = Rules()) -> tuple[float, str]:
    """Closed-form best price and the reason for it."""
    if not usable or not np.isfinite(beta):
        return base_price, "keep: price effect not clear enough"
    lo, hi = rules.bounds(base_price)
    cost = rules.cost_ratio * base_price
    if beta >= -1:
        return hi, "inelastic: raise to the cap"
    p = cost * beta / (1 + beta)
    if p > hi:
        return hi, "raise: capped at +{:.0%}".format(rules.max_change)
    if p < lo:
        return lo, "cut: stopped at the floor"
    return p, "markup rule"


def optimal_price_numeric(demand, cost: float, lo: float, hi: float) -> float:
    """Best price for any demand curve q(p), by bounded 1-D search."""
    res = minimize_scalar(lambda p: -(p - cost) * demand(p), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-6})
    return float(res.x)


def recommend(elasticities: pd.DataFrame, base_prices: pd.Series, rules: Rules = Rules()) -> pd.DataFrame:
    """One recommended regular price per product."""
    rec = elasticities.merge(base_prices.rename("base_price"), left_on="product_id", right_index=True)
    out = rec.apply(lambda r: optimal_price(r["base_price"], r["beta"], bool(r["usable"]), rules),
                    axis=1, result_type="expand")
    rec["recommended_price"], rec["reason"] = out[0], out[1]
    rec["price_change"] = rec["recommended_price"] / rec["base_price"] - 1
    return rec


def backtest(rows: pd.DataFrame, rec: pd.DataFrame, rules: Rules = Rules()) -> pd.DataFrame:
    """Projected effect of charging the recommended regular price in past weeks.

    For each non-promotion week: keep what really sold at the real price, and
    project units at the new price with the product's elasticity. Also run it at
    both ends of the elasticity's 95% interval to get a range. These are
    model-based projections, not observed outcomes.
    """
    r = rows.merge(rec[["product_id", "beta", "ci_low", "ci_high", "price_change"]], on="product_id")
    cost = rules.cost_ratio * r["base_price"]
    new_price = r["base_price"] * (1 + r["price_change"])
    ratio = new_price / r["price"]
    out = r[["product_id", "category"]].copy()
    out["units"], out["revenue"] = r["units"], r["units"] * r["price"]
    out["profit"] = (r["price"] - cost) * r["units"]
    for tag, b in [("", r["beta"]), ("_low", r["ci_low"]), ("_high", r["ci_high"])]:
        units = r["units"] * ratio ** b
        out[f"new_units{tag}"] = units
        out[f"new_revenue{tag}"] = units * new_price
        out[f"new_profit{tag}"] = (new_price - cost) * units
    return out


def summarize_backtest(bt: pd.DataFrame, by: str | None = "category") -> pd.DataFrame:
    keys = [by] if by else []
    g = bt.groupby(keys, observed=True) if keys else bt.assign(_all="All").groupby("_all")
    s = g[[c for c in bt.columns if c not in ("product_id", "category")]].sum()

    def pct(new, old):
        return s[new] / s[old] - 1

    out = pd.DataFrame({
        "units_change": pct("new_units", "units"),
        "revenue_change": pct("new_revenue", "revenue"),
        "profit_change": pct("new_profit", "profit"),
        # Larger |beta| (ci_low) loses more units when price rises, so it's the pessimistic end
        # for price rises; take min/max so the range is right whichever way prices moved.
        "profit_change_min": np.minimum(pct("new_profit_low", "profit"), pct("new_profit_high", "profit")),
        "profit_change_max": np.maximum(pct("new_profit_low", "profit"), pct("new_profit_high", "profit")),
        "profit_before": s["profit"],
        "profit_after": s["new_profit"],
    })
    return out.reset_index().rename(columns={"_all": "segment", by or "_all": "segment"})
