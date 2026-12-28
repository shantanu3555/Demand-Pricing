"""Calculations behind the dashboard (app.py). No Streamlit in here, so it is testable.

The app runs on the small result files in reports/, so it needs neither the raw
dataset nor the trained model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .pricing import Rules, optimal_price

FORECAST_FILE = "forecast_index.csv"


def build_forecast_index(source: str) -> pd.DataFrame:
    """Hold-out forecasts summed over stores, as an index (100 = average actual week).

    An index instead of units, so the public repo doesn't republish sales figures.
    """
    out = config.report_dir(source)
    pred = pd.read_parquet(out / "holdout_predictions.parquet")
    pred["product_id"] = pred["product_id"].astype("int64")
    columns = {"units": "actual", "pred_lightgbm_tuned": "forecast", "pred_naive_last_week": "last_week"}
    weekly = pred.groupby(["product_id", "week"])[list(columns)].sum().rename(columns=columns)
    scale = weekly.groupby("product_id")["actual"].transform("mean")
    index = weekly.div(scale, axis=0).mul(100).round(1).reset_index()
    index.to_csv(out / FORECAST_FILE, index=False)
    return index


def load_products(source: str = "real") -> pd.DataFrame:
    products = pd.read_csv(config.REPORTS / source / "price_recommendations.csv")
    products["name"] = (products["description"].str.title().str.replace(r"^Pl ", "Private Label ", regex=True)
                        + " (" + products["product_size"].str.lower() + ")")
    products["category"] = products["category"].str.capitalize()
    return products.sort_values(["category", "name"]).reset_index(drop=True)


def load_forecasts(source: str = "real") -> pd.DataFrame:
    return pd.read_csv(config.REPORTS / source / FORECAST_FILE, parse_dates=["week"])


def simulate(price, base_price: float, beta: float, cost_ratio: float) -> dict:
    """Change in units, revenue and profit vs. charging the current regular price."""
    ratio = np.asarray(price, dtype=float) / base_price
    units = ratio ** beta
    return {
        "units": units - 1,
        "revenue": ratio * units - 1,
        "profit": (ratio - cost_ratio) / (1 - cost_ratio) * units - 1,
    }


def simulate_range(price, product, cost_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Profit change at both ends of the elasticity's 95% interval, as (low, high)."""
    ends = [simulate(price, product["base_price"], product[b], cost_ratio)["profit"] for b in ("ci_low", "ci_high")]
    return np.minimum(*ends), np.maximum(*ends)


def recommendations(products: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    """Best price for every product under the chosen assumptions, with its projected effect."""
    rows = []
    for _, p in products.iterrows():
        price, reason = optimal_price(p["base_price"], p["beta"], bool(p["usable"]), rules)
        effect = simulate(price, p["base_price"], p["beta"], rules.cost_ratio)
        low, high = simulate_range(price, p, rules.cost_ratio)
        rows.append({"new_price": price, "change": price / p["base_price"] - 1, "why": reason,
                     **{k: float(v) for k, v in effect.items()},
                     "profit_low": float(low), "profit_high": float(high)})
    return pd.concat([products.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def profit_curve(product, cost_ratio: float, span: float = 0.30, points: int = 121) -> pd.DataFrame:
    prices = product["base_price"] * np.linspace(1 - span, 1 + span, points)
    low, high = simulate_range(prices, product, cost_ratio)
    return pd.DataFrame({"price": prices, "low": low, "high": high,
                         **simulate(prices, product["base_price"], product["beta"], cost_ratio)})


def wmape(actual: pd.Series, predicted: pd.Series) -> float:
    return float((actual - predicted).abs().sum() / actual.abs().sum())
