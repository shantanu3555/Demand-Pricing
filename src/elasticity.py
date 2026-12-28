"""Price elasticity per product: "if the price goes up 1%, demand changes by beta %".

Model, one regression per product, pooled over stores:

    log(units) = beta * log(price) + ads + display + season + holidays
                 + store fixed effect + year fixed effect + error

* Log-log: the coefficient on log(price) *is* the elasticity.
* Store fixed effects: compare each store with itself, so "big stores have
  different prices" can't pass for a price effect.
* Ad and display controls: price cuts usually come with ads. Without these
  controls the ad effect would be credited to the price cut (omitted variable bias).
* Standard errors clustered by store: weeks of the same store are not independent.

Then partial pooling (empirical Bayes): a product with few price changes gets a
noisy estimate, so it is pulled toward its category average, by an amount set
by how noisy it is. Well-measured products barely move.

Why not just use LightGBM? It forecasts well, but its price response is
piecewise flat and it was never asked to separate price from everything that
moves with price. For setting prices we want an effect we can interpret and
put a confidence interval on. `lightgbm_implied` compares the two anyway.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .features import TARGET, trainable

CONTROLS = ["feature", "display", "woy_sin", "woy_cos", "holiday_week", "super_bowl_week"]
FORMULA = "log_units ~ log_price + " + " + ".join(CONTROLS) + " + C(store) + C(year)"
MIN_ROWS = 300            # skip products with too little data
MIN_PRICE_SPREAD = 0.02   # skip products whose price (log) barely varies


def model_frame(feats: pd.DataFrame) -> pd.DataFrame:
    """Observed weeks, with a few obviously broken price records removed."""
    d = trainable(feats).copy()
    ratio = d["price"] / d["base_price"]
    d = d[(ratio > 0.3) & (ratio < 2.0)]  # 74 rows in the real data: likely data-entry errors
    d["log_units"] = np.log(d[TARGET])    # every observed week has >= 1 unit sold
    d["store"] = d["store_id"].astype(str)
    d["year"] = d["week"].dt.year.astype(str)
    return d


def estimate(frame: pd.DataFrame) -> pd.DataFrame:
    """One regression per product -> raw elasticity, standard error, CI."""
    rows = []
    for pid, d in frame.groupby("product_id", observed=True):
        base = {
            "product_id": pid,
            "category": str(d["category"].iloc[0]),
            "description": str(d["description"].iloc[0]) if "description" in d else str(pid),
            "product_size": str(d["product_size"].iloc[0]) if "product_size" in d else "",
            "rows": len(d),
            "price_spread": float(d["log_price"].std()),
        }
        if len(d) < MIN_ROWS or base["price_spread"] < MIN_PRICE_SPREAD:
            rows.append(base | {"beta_raw": np.nan, "se_raw": np.nan, "r2": np.nan})
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols(FORMULA, data=d).fit(
                cov_type="cluster", cov_kwds={"groups": d["store"].astype("category").cat.codes}
            )
        rows.append(base | {
            "beta_raw": float(fit.params["log_price"]),
            "se_raw": float(fit.bse["log_price"]),
            "r2": float(fit.rsquared),
            "ad_lift": float(np.exp(fit.params["feature"])),
            "display_lift": float(np.exp(fit.params["display"])),
        })
    return shrink(pd.DataFrame(rows))


def shrink(est: pd.DataFrame) -> pd.DataFrame:
    """Empirical-Bayes partial pooling of each product toward its category mean.

    weight = tau^2 / (tau^2 + se^2), where tau^2 is the real spread of
    elasticities between products in the category (total variance minus the
    part explained by estimation noise).
    """
    est = est.copy()
    est["beta"], est["sd"], est["weight"], est["category_mean"] = np.nan, np.nan, np.nan, np.nan
    for cat, g in est.dropna(subset=["beta_raw"]).groupby("category"):
        b, se2 = g["beta_raw"].to_numpy(), g["se_raw"].to_numpy() ** 2
        mean = float(np.average(b, weights=1 / se2))
        tau2 = max(float(np.var(b, ddof=1) - se2.mean()), 0.01) if len(b) > 1 else 0.25
        w = tau2 / (tau2 + se2)
        est.loc[g.index, "beta"] = w * b + (1 - w) * mean
        est.loc[g.index, "sd"] = np.sqrt(tau2 * se2 / (tau2 + se2))
        est.loc[g.index, "weight"] = w
        est.loc[g.index, "category_mean"] = mean
    est["ci_low"] = est["beta"] - 1.96 * est["sd"]
    est["ci_high"] = est["beta"] + 1.96 * est["sd"]
    # Only act on products where we're confident demand falls when price rises.
    est["usable"] = est["ci_high"] < 0
    return est.sort_values("beta").reset_index(drop=True)


def lightgbm_implied(booster, rows: pd.DataFrame, features: list[str], step: float = 0.10) -> pd.DataFrame:
    """Elasticity the forecasting model implies: nudge price +/-10%, see how demand moves."""
    def with_price(factor: float) -> pd.DataFrame:
        x = rows[features].copy()
        new_price = rows["price"] * factor
        recent = rows["price"] / rows["price_vs_recent"]
        x["price"] = new_price
        x["log_price"] = np.log(new_price)
        x["discount_pct"] = (1 - new_price / rows["base_price"]).clip(0, 0.9)
        x["price_vs_recent"] = new_price / recent
        x["any_promo"] = ((x["discount_pct"] > 0.05) | (x["feature"] == 1) | (x["display"] == 1)).astype(int)
        return x

    up = booster.predict(with_price(1 + step))
    down = booster.predict(with_price(1 - step))
    arc = (np.log(np.clip(up, 1e-6, None)) - np.log(np.clip(down, 1e-6, None))) / (np.log(1 + step) - np.log(1 - step))
    out = rows[["product_id"]].assign(lgbm_elasticity=arc)
    res = out.groupby("product_id", observed=True)["lgbm_elasticity"].median().reset_index()
    return res.assign(product_id=res["product_id"].astype("int64"))
