"""Exploratory data analysis: summary numbers and the charts used in the README.

Charts answer the four questions that shape the modelling:
1. Is there a trend or seasonality?            -> weekly units by category, seasonality
2. How skewed are sales?                       -> distribution (why WMAPE, not MAPE)
3. How much do promotions move sales?          -> promotion lift
4. Is there a visible price-demand relation?   -> price vs sales, slope = rough elasticity
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .features import KEYS
from .plots import AXIS, INK, INK_2, SERIES
from .plots import head as _head
from .plots import legend_row as _legend_row
from .plots import spread as _spread
from .plots import style as _style


def _sales_index(df: pd.DataFrame) -> pd.Series:
    """Units divided by the series' average non-promo week: 1.0 = a normal week.

    Lets us pool stores and products of very different sizes on one chart.
    """
    normal = df[df["any_promo"] == 0].groupby(KEYS)["units"].mean().rename("normal_units")
    return df["units"] / df.join(normal, on=KEYS)["normal_units"]


def run(df: pd.DataFrame, source: str) -> dict:
    out_dir = config.report_dir(source)
    fig_dir = out_dir / "figures"
    obs = df[df["is_observed"] == 1].copy()
    obs["any_promo"] = ((obs["discount_pct"] > 0.05) | (obs["feature"] == 1) | (obs["display"] == 1)).astype(int)
    obs["sales_index"] = _sales_index(obs)
    categories = sorted(obs["category"].dropna().unique())[: len(SERIES)]
    color = dict(zip(categories, SERIES))

    # 1. Weekly units by category --------------------------------------------
    weekly = obs.groupby(["week", "category"])["units"].sum().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for cat in categories:
        ax.plot(weekly.index, weekly[cat], color=color[cat], linewidth=1.6, label=cat.title())
    ends = {cat: float(weekly[cat].iloc[-1]) for cat in categories}
    gap = 0.045 * (np.nanmax(weekly.values) - np.nanmin(weekly.values))
    for cat, y in _spread(ends, gap).items():
        ax.annotate(cat.title(), (weekly.index[-1], y), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_ylabel("Units per week (all stores)")
    _legend_row(ax, len(categories))
    _style(ax)
    _head(ax, "Weekly units sold by category",
          "Spikes are promotion weeks and holidays; look for a repeating yearly shape.", source)
    fig.savefig(fig_dir / "01_weekly_units_by_category.png")
    plt.close(fig)

    # 2. Distribution of weekly units ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.8))
    # Log-spaced bins snapped to whole units, so small counts (1, 2, 3) don't fall between bins.
    edges = np.unique(np.floor(np.logspace(0, np.log10(max(obs["units"].max(), 10)) + 0.01, 40)))
    bins = np.append(edges, edges[-1] + 1) - 0.5
    ax.hist(obs["units"].clip(lower=1), bins=bins, color=SERIES[0], edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Units per store-week (log scale)")
    ax.set_ylabel("Store-weeks")
    med = obs["units"].median()
    top = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, top)
    ax.axvline(med, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate(f"median {med:.0f}", (med, top), xytext=(5, -2), textcoords="offset points",
                va="top", color=INK, fontsize=9)
    _style(ax)
    _head(ax, "How many units does one product sell in one store per week?",
          "Right-skewed counts: a few big weeks dominate, so we score with WMAPE.", source, lift=-16)
    fig.savefig(fig_dir / "02_units_distribution.png")
    plt.close(fig)

    # 3. Promotion lift --------------------------------------------------------
    promo_type = np.select(
        [
            (obs["feature"] == 1) & (obs["display"] == 1),
            obs["display"] == 1,
            obs["feature"] == 1,
            obs["discount_pct"] > 0.05,
        ],
        ["Ad + display", "In-store display", "Feature ad", "Price cut only"],
        default="No promotion",
    )
    order = ["No promotion", "Price cut only", "Feature ad", "In-store display", "Ad + display"]
    lift = obs.assign(promo_type=promo_type).groupby("promo_type")["sales_index"].median().reindex(order)
    share = pd.Series(promo_type).value_counts(normalize=True).reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(order, lift.values, color=SERIES[0], width=0.6)
    for bar, value, sh in zip(bars, lift.values, share.values):
        if np.isfinite(value):
            ax.annotate(f"{value:.2f}×", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)
            ax.annotate(f"{sh:.0%} of weeks", (bar.get_x() + bar.get_width() / 2, 0), xytext=(0, 4),
                        textcoords="offset points", ha="center", color="white", fontsize=8)
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_ylabel("Median sales index (1.0 = normal week)")
    _style(ax)
    _head(ax, "Sales in a promotion week vs a normal week",
          "Each store-product is compared with its own normal weeks.", source, lift=-16)
    fig.savefig(fig_dir / "03_promotion_lift.png")
    plt.close(fig)

    # 4. Price vs sales, one panel per category --------------------------------
    pv = obs[(obs["sales_index"] > 0) & (obs["feature"] == 0) & (obs["display"] == 0)].copy()
    pv["price_index"] = pv["price"] / pv.groupby(KEYS)["base_price"].transform("median")
    slopes = {}
    fig, axes = plt.subplots(1, len(categories), figsize=(12, 3.6), sharey=True)
    for ax, cat in zip(np.atleast_1d(axes), categories):
        d = pv[pv["category"] == cat]
        x, y = np.log(d["price_index"]), np.log(d["sales_index"])
        slope, intercept = np.polyfit(x, y, 1)
        slopes[cat] = round(float(slope), 2)
        ax.scatter(d["price_index"], d["sales_index"], s=10, color=SERIES[0], alpha=0.15, linewidths=0)
        xs = np.linspace(d["price_index"].quantile(0.01), d["price_index"].quantile(0.99), 50)
        ax.plot(xs, np.exp(intercept) * xs**slope, color=INK, linewidth=1.6)
        ax.set_yscale("log")
        lo, hi = d["price_index"].quantile([0.002, 0.998])
        ax.set_xlim(lo - 0.05, hi + 0.05)  # a handful of extreme price records would squash the panel
        ax.set_title(cat.title(), fontsize=10)
        ax.annotate(f"slope ≈ {slope:.2f}", (0.97, 0.94), xycoords="axes fraction", ha="right",
                    va="top", color=INK, fontsize=9)
        ax.set_xlabel("Price ÷ usual price")
        _style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Sales index (log)")
    _head(first, "Cheaper weeks sell more: the slope is a first guess at price elasticity",
          "Weeks without ads or displays only, so the slope is mostly the price effect.", source, lift=8)
    fig.savefig(fig_dir / "04_price_vs_sales.png")
    plt.close(fig)

    # 5. Seasonality -----------------------------------------------------------
    season = obs.assign(woy=obs["week"].dt.isocalendar().week.astype(int))
    season = season[season["any_promo"] == 0].groupby(["woy", "category"])["sales_index"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 4))
    for cat in categories:
        smooth = season[cat].rolling(3, center=True, min_periods=1).mean()
        ax.plot(season.index, smooth, color=color[cat], linewidth=1.6, label=cat.title())
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_xlabel("Week of year")
    ax.set_ylabel("Sales index (1.0 = normal)")
    ax.set_xlim(1, 52)
    _legend_row(ax, len(categories))
    _style(ax)
    _head(ax, "Seasonality: average non-promo week by week of the year",
          "3-week smoothing. Promotion weeks removed so they don't fake a seasonal peak.", source)
    fig.savefig(fig_dir / "05_seasonality.png")
    plt.close(fig)

    # Summary -----------------------------------------------------------------
    gap = df.groupby(KEYS)["is_observed"].apply(lambda s: 1 - s.mean())
    summary = {
        "source": source,
        "rows_observed": int(len(obs)),
        "series": int(df.groupby(KEYS).ngroups),
        "weeks": int(df["week"].nunique()),
        "date_range": [str(df["week"].min().date()), str(df["week"].max().date())],
        "promo_week_share": round(float(obs["any_promo"].mean()), 3),
        "median_units_per_store_week": float(med),
        "zero_sales_share": round(float((obs["units"] == 0).mean()), 3),
        "series_with_gaps_over_10pct": int((gap > 0.10).sum()),
        "extreme_price_rows": int(((obs["price"] / obs["base_price"] > 2) | (obs["price"] / obs["base_price"] < 0.3)).sum()),
        "promotion_lift_median": {k: round(float(v), 2) for k, v in lift.dropna().items()},
        "price_slope_by_category": slopes,
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
