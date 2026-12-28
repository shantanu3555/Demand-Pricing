"""Feature engineering for one-week-ahead demand forecasting.

The leakage rule: a feature for week t may use
  * anything the retailer *decides* for week t in advance (price, promotions),
  * the calendar,
  * sales from weeks before t only (every units-based feature is shifted by >= 1).

Because of that rule, features can be computed once on the full table and then
split by time without leaking the future. tests/test_features.py checks it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

KEYS = ["store_id", "product_id"]
TARGET = "units"

CATEGORICAL = ["store_id", "product_id", "category", "segment"]
PRICE_PROMO = [
    "price", "base_price", "log_price", "discount_pct", "price_vs_recent",
    "feature", "display", "tpr_only", "any_promo", "promo_last_week", "discount_last_week",
]
# No raw week counter: tree models can't extrapolate it past the training weeks,
# and the lag / rolling features already carry the current sales level.
CALENDAR = ["week_of_year", "woy_sin", "woy_cos", "month", "holiday_week", "super_bowl_week"]
HISTORY = [
    "units_lag_1", "units_lag_2", "units_lag_4", "units_lag_52",
    "roll_mean_4", "roll_mean_8", "roll_mean_13", "roll_std_4", "mean_to_date",
]
FEATURES = CATEGORICAL + PRICE_PROMO + CALENDAR + HISTORY

FEATURE_GROUPS = {
    "Store / product": CATEGORICAL,
    "Price": ["price", "base_price", "log_price", "discount_pct", "price_vs_recent", "discount_last_week"],
    "Promotion": ["feature", "display", "tpr_only", "any_promo", "promo_last_week"],
    "Calendar": CALENDAR,
    "Sales history": HISTORY,
}
FEATURE_LABELS = {
    "store_id": "Store", "product_id": "Product", "category": "Category", "segment": "Store segment",
    "price": "Price", "base_price": "Regular price", "log_price": "Log price",
    "discount_pct": "Discount %", "price_vs_recent": "Price vs last 4 weeks",
    "feature": "Feature ad", "display": "In-store display", "tpr_only": "Price cut, no ad/display",
    "any_promo": "Any promotion", "promo_last_week": "Promotion last week",
    "discount_last_week": "Discount last week",
    "week_of_year": "Week of year", "woy_sin": "Season (sin)", "woy_cos": "Season (cos)",
    "month": "Month", "holiday_week": "Holiday week", "super_bowl_week": "Super Bowl week",
    "units_lag_1": "Sales last week", "units_lag_2": "Sales 2 weeks ago",
    "units_lag_4": "Sales 4 weeks ago", "units_lag_52": "Sales same week last year",
    "roll_mean_4": "Avg sales, last 4 weeks", "roll_mean_8": "Avg sales, last 8 weeks",
    "roll_mean_13": "Avg sales, last 13 weeks", "roll_std_4": "Sales volatility, 4 weeks",
    "mean_to_date": "Avg sales to date",
}

# Super Bowl Sundays in the data period (snacks and frozen pizza spike that week).
SUPER_BOWL = pd.to_datetime(["2009-02-01", "2010-02-07", "2011-02-06", "2012-02-05"])


def _within_week(week_end: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """1 if any of `dates` falls in the 7 days ending on week_end."""
    start = week_end - pd.Timedelta(days=6)
    d = dates.to_numpy()
    hit = (d[None, :] >= start.to_numpy()[:, None]) & (d[None, :] <= week_end.to_numpy()[:, None])
    return pd.Series(hit.any(axis=1).astype(int), index=week_end.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all model features. Input: the cleaned weekly grid from src.data."""
    out = df.sort_values(KEYS + ["week_idx"]).copy()
    g = out.groupby(KEYS, sort=False)

    # ---- Price and promotion (known in advance for week t) --------------
    out["log_price"] = np.log(out["price"])
    recent_price = g["price"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    out["price_vs_recent"] = out["price"] / recent_price  # < 1 means "cheaper than lately"
    out["any_promo"] = ((out["discount_pct"] > 0.05) | (out["feature"] == 1) | (out["display"] == 1)).astype(int)
    g = out.groupby(KEYS, sort=False)  # regroup so the new column is visible
    out["promo_last_week"] = g["any_promo"].shift(1)       # captures the post-promo dip
    out["discount_last_week"] = g["discount_pct"].shift(1)

    # ---- Calendar ---------------------------------------------------------
    out["week_of_year"] = out["week"].dt.isocalendar().week.astype(int)
    out["woy_sin"] = np.sin(2 * np.pi * out["week_of_year"] / 52)
    out["woy_cos"] = np.cos(2 * np.pi * out["week_of_year"] / 52)
    out["month"] = out["week"].dt.month
    weeks = pd.Series(out["week"].unique())
    holidays = USFederalHolidayCalendar().holidays(weeks.min() - pd.Timedelta(days=7), weeks.max())
    hol = pd.Series(_within_week(weeks, holidays).to_numpy(), index=weeks)
    bowl = pd.Series(_within_week(weeks, SUPER_BOWL).to_numpy(), index=weeks)
    out["holiday_week"] = out["week"].map(hol).astype(int)
    out["super_bowl_week"] = out["week"].map(bowl).astype(int)

    # ---- Sales history (past weeks only) ---------------------------------
    units = g[TARGET]
    for lag in (1, 2, 4, 52):
        out[f"units_lag_{lag}"] = units.shift(lag)
    for w in (4, 8, 13):
        out[f"roll_mean_{w}"] = units.transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
    out["roll_std_4"] = units.transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    out["mean_to_date"] = units.transform(lambda s: s.shift(1).expanding().mean())

    for col in CATEGORICAL:
        if col in out:
            out[col] = out[col].astype("category")
        else:  # e.g. a dataset without store segments
            out[col] = pd.Categorical(["NA"] * len(out))
    return out


def trainable(df: pd.DataFrame) -> pd.DataFrame:
    """Rows we can learn from or score on: weeks that were actually observed."""
    return df[(df["is_observed"] == 1) & df[TARGET].notna()]
