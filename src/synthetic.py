"""Synthetic retail data with the same columns as the dunnhumby dataset.

Why it exists:
1. The whole pipeline can be built and tested before the real file arrives.
2. The true price elasticity and promotion lifts are *known*, so we can check
   whether our models recover them. That is impossible on real data.

Demand model (per store, product, week):
    mean = level * seasonality * (price / reference_price) ** elasticity
                 * feature_lift ** feature * display_lift ** display
    units ~ Gamma-Poisson(mean)   (Poisson with extra noise, like real counts)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

CATEGORIES = {
    # name: (base price range, mean elasticity, seasonal amplitude, peak week)
    "BAG SNACKS": ((2.5, 3.5), -2.0, 0.15, 5),
    "COLD CEREAL": ((3.0, 4.5), -1.6, 0.05, 36),
    "FROZEN PIZZA": ((4.0, 6.0), -2.4, 0.20, 3),
    "ORAL HYGIENE PRODUCTS": ((3.5, 6.0), -1.2, 0.03, 20),
}
SEGMENTS = ["UPSCALE", "MAINSTREAM", "VALUE"]
FEATURE_LIFT = 1.35
DISPLAY_LIFT = 1.50
SUPER_BOWL = pd.to_datetime(["2009-02-01", "2010-02-07", "2011-02-06"])


def generate(
    n_stores: int = 15,
    products_per_category: int = 3,
    n_weeks: int = 156,
    seed: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2009-01-14", periods=n_weeks, freq="7D")
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    super_bowl_week = np.isin(weeks, [d + pd.Timedelta(days=(2 - d.dayofweek) % 7) for d in SUPER_BOWL])

    # ---- Products --------------------------------------------------------
    products, elasticity = [], {}
    pid = 1_000_000_001
    for cat, ((lo, hi), mean_e, _, _) in CATEGORIES.items():
        for j in range(products_per_category):
            e = float(np.clip(rng.normal(mean_e, 0.3), -3.5, -0.6))
            elasticity[pid] = round(e, 3)
            products.append(
                {
                    "product_id": pid,
                    "description": f"{cat.split()[0].title()} item {j + 1}",
                    "manufacturer": f"MFR {rng.integers(1, 6)}",
                    "category": cat,
                    "sub_category": cat,
                    "product_size": f"{rng.integers(8, 32)} OZ",
                    "_base": round(float(rng.uniform(lo, hi)), 2),
                    "_pop": float(rng.lognormal(np.log(25), 0.5)),
                }
            )
            pid += 1
    products = pd.DataFrame(products)

    # ---- Stores ----------------------------------------------------------
    stores = pd.DataFrame(
        {
            "store_id": np.arange(1, n_stores + 1) * 100 + 7,
            "store_name": [f"STORE {i + 1}" for i in range(n_stores)],
            "city": rng.choice(["CINCINNATI", "HOUSTON", "DAYTON", "LOUISVILLE"], n_stores),
            "state": rng.choice(["OH", "TX", "KY"], n_stores),
            "segment": rng.choice(SEGMENTS, n_stores),
            "sales_area": rng.integers(20_000, 80_000, n_stores),
            "avg_weekly_baskets": rng.integers(8_000, 30_000, n_stores),
        }
    )
    size = (stores["sales_area"] / stores["sales_area"].mean()).to_numpy()

    # ---- Weekly transactions --------------------------------------------
    rows = []
    for s_i, store in stores.iterrows():
        for _, prod in products.iterrows():
            cat_cfg = CATEGORIES[prod["category"]]
            amp, peak = cat_cfg[2], cat_cfg[3]
            e = elasticity[prod["product_id"]]

            # Regular price: one permanent change at a random week for half the series.
            base = np.full(n_weeks, prod["_base"])
            if rng.random() < 0.5:
                base[rng.integers(40, 120):] *= rng.choice([0.95, 1.05, 1.08])
            base = base.round(2)

            tpr = rng.random(n_weeks) < 0.12
            discount = np.where(tpr, rng.uniform(0.10, 0.35, n_weeks), 0.0)
            price = (base * (1 - discount)).round(2)
            feature = ((rng.random(n_weeks) < np.where(tpr, 0.35, 0.02))).astype(int)
            display = ((rng.random(n_weeks) < np.where(tpr, 0.30, 0.02))).astype(int)

            season = 1 + amp * np.cos(2 * np.pi * (woy - peak) / 52)
            if prod["category"] == "BAG SNACKS":
                season = season * np.where(super_bowl_week, 1.6, 1.0)
            level = prod["_pop"] * size[s_i] * (1 + 0.0015 * np.arange(n_weeks))  # mild growth

            mean = (
                level
                * season
                * (price / prod["_base"]) ** e
                * FEATURE_LIFT**feature
                * DISPLAY_LIFT**display
            )
            units = rng.poisson(mean * rng.gamma(10, 1 / 10, n_weeks))

            observed = rng.random(n_weeks) > 0.03  # 3% of weeks missing
            start = 0 if rng.random() > 0.05 else int(rng.integers(100, 130))  # few late launches
            observed[:start] = False

            for w in np.flatnonzero(observed):
                visits = int(round(units[w] * rng.uniform(0.85, 0.95)))
                rows.append(
                    (weeks[w], store["store_id"], prod["product_id"], int(units[w]), visits,
                     int(round(visits * 0.95)), round(units[w] * price[w], 2), price[w], base[w],
                     feature[w], display[w], int(tpr[w] and not feature[w] and not display[w]))
                )

    tx = pd.DataFrame(
        rows,
        columns=["week", "store_id", "product_id", "units", "visits", "households", "spend",
                 "price", "base_price", "feature", "display", "tpr_only"],
    )
    truth = {
        "elasticity": {str(k): v for k, v in elasticity.items()},
        "feature_lift": FEATURE_LIFT,
        "display_lift": DISPLAY_LIFT,
        "note": "Ground truth for the synthetic data only. Not real-world numbers.",
    }
    return tx, products.drop(columns=["_base", "_pop"]), stores, truth
