"""Day 3 runner: elasticities, price recommendations, backtest, charts.

Two elasticity fits:
  * on the weeks *before* the hold-out -> used for the backtest, so the
    projected profit is never computed with an estimate that saw those weeks;
  * on all weeks -> used for the live recommendations (and the app).
"""
from __future__ import annotations

import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, evaluate
from .elasticity import estimate, lightgbm_implied, model_frame
from .features import FEATURES
from .plots import AXIS, INK, INK_2, NEUTRAL, SERIES, head, legend_row, style
from .pricing import Rules, backtest, recommend, summarize_backtest

VALIDATION_DIR = config.REPORTS / "validation"
COST_SCENARIOS = [0.50, 0.60, 0.65, 0.70, 0.80]


def _base_prices(frame: pd.DataFrame, last_weeks: int = 13) -> pd.Series:
    """Each product's current regular price: median over its last 13 weeks."""
    recent = frame[frame["week_idx"] > frame["week_idx"].max() - last_weeks]
    return recent.groupby("product_id", observed=True)["base_price"].median()


# ---------------------------------------------------------------------------
# Elasticity
# ---------------------------------------------------------------------------
def run_elasticity(feats: pd.DataFrame, source: str) -> dict:
    out = config.report_dir(source)
    frame = model_frame(feats)
    cutoff = evaluate.holdout_start(feats)
    est_dev = estimate(frame[frame["week_idx"] < cutoff])
    est_all = estimate(frame)
    for est in (est_dev, est_all):
        est["product_id"] = est["product_id"].astype("int64")
    est_dev.to_csv(out / "elasticity_before_holdout.csv", index=False)
    est_all.to_csv(out / "elasticity.csv", index=False)

    summary = {
        "products": int(len(est_all)),
        "estimated": int(est_all["beta_raw"].notna().sum()),
        "usable_for_pricing": int(est_all["usable"].sum()),
        "median_elasticity": round(float(est_all["beta"].median()), 2),
        "by_category": est_all.groupby("category")["beta"].median().round(2).to_dict(),
        "elastic_share": round(float((est_all["beta"] < -1).mean()), 3),
        "median_ad_lift": round(float(est_all["ad_lift"].median()), 2),
        "median_display_lift": round(float(est_all["display_lift"].median()), 2),
    }

    # Does the forecasting model agree? (Predictive vs. explicit price effect.)
    model_path = config.MODELS / source / "lightgbm_tuned.txt"
    if model_path.exists():
        booster = lgb.Booster(model_file=str(model_path))
        test = frame[(frame["week_idx"] >= cutoff) & (frame["any_promo"] == 0)]
        sample = test.sample(min(20_000, len(test)), random_state=config.RANDOM_STATE)
        implied = lightgbm_implied(booster, sample, FEATURES)
        both = est_all.merge(implied, on="product_id").dropna(subset=["beta"])
        both.to_csv(out / "elasticity_vs_lightgbm.csv", index=False)
        summary["lightgbm_median_elasticity"] = round(float(both["lgbm_elasticity"].median()), 2)
        summary["correlation_with_lightgbm"] = round(float(both[["beta", "lgbm_elasticity"]].corr().iloc[0, 1]), 2)

    if source == "synthetic":
        summary["synthetic_check"] = _validate_synthetic(est_all)

    _chart_elasticities(est_all, out / "figures", source)
    (out / "elasticity_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _validate_synthetic(est: pd.DataFrame) -> dict:
    truth = json.loads((config.DATA_PROCESSED / "synthetic_truth.json").read_text())["elasticity"]
    e = est.assign(true=est["product_id"].astype(str).map(truth)).dropna(subset=["true", "beta"])
    check = {
        "mae": round(float((e["beta"] - e["true"]).abs().mean()), 3),
        "correlation": round(float(e[["beta", "true"]].corr().iloc[0, 1]), 3),
        "ci_coverage": round(float(((e["true"] >= e["ci_low"]) & (e["true"] <= e["ci_high"])).mean()), 3),
        "products": int(len(e)),
    }
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    e.to_csv(VALIDATION_DIR / "synthetic_elasticity_check.csv", index=False)
    (VALIDATION_DIR / "synthetic_elasticity_check.json").write_text(json.dumps(check, indent=2))

    fig, ax = plt.subplots(figsize=(6, 5.2))
    lims = [min(e["true"].min(), e["ci_low"].min()) - 0.2, max(e["true"].max(), e["ci_high"].max()) + 0.2]
    ax.plot(lims, lims, color=AXIS, linewidth=1, zorder=1)
    ax.errorbar(e["true"], e["beta"], yerr=1.96 * e["sd"], fmt="o", color=SERIES[0], ecolor=SERIES[0],
                elinewidth=1, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=2)
    ax.annotate("perfect estimate", (lims[1], lims[1]), xytext=(-4, -14), textcoords="offset points",
                ha="right", color=INK_2, fontsize=8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True elasticity (built into the synthetic data)")
    ax.set_ylabel("Estimated elasticity (95% interval)")
    style(ax, grid_axis="both")
    head(ax, "The elasticity model recovers known answers",
         f"SYNTHETIC DATA check: error {check['mae']:.2f}, correlation {check['correlation']:.2f}, "
         f"{check['ci_coverage']:.0%} of intervals contain the truth.", "real", lift=-16)
    fig.savefig(VALIDATION_DIR / "12_synthetic_elasticity_check.png")
    plt.close(fig)
    return check


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
def run_pricing(feats: pd.DataFrame, source: str) -> dict:
    out = config.report_dir(source)
    est_dev = pd.read_csv(out / "elasticity_before_holdout.csv")
    est_all = pd.read_csv(out / "elasticity.csv")
    frame = model_frame(feats)
    frame["product_id"] = frame["product_id"].astype("int64")  # plain ids for joining with the CSVs
    cutoff = evaluate.holdout_start(feats)
    dev, test = frame[frame["week_idx"] < cutoff], frame[frame["week_idx"] >= cutoff]

    # Backtest: recommendations made with pre-hold-out data, applied to hold-out normal weeks.
    rec_dev = recommend(est_dev, _base_prices(dev))
    rows = test[test["any_promo"] == 0]
    bt = backtest(rows, rec_dev)
    by_cat = summarize_backtest(bt, "category")
    total = summarize_backtest(bt, None)
    table = pd.concat([by_cat, total], ignore_index=True)
    table.to_csv(out / "pricing_backtest.csv", index=False)

    # Live recommendations from all weeks.
    rec = recommend(est_all, _base_prices(frame))
    cols = ["product_id", "description", "product_size", "category", "base_price", "recommended_price", "price_change",
            "beta", "ci_low", "ci_high", "usable", "reason"]
    rec[cols].sort_values(["category", "price_change"]).to_csv(out / "price_recommendations.csv", index=False)

    # How much does the answer depend on the cost assumption?
    sens = []
    for cr in COST_SCENARIOS:
        rules = Rules(cost_ratio=cr)
        r = recommend(est_dev, _base_prices(dev), rules)
        t = summarize_backtest(backtest(rows, r, rules), None).iloc[0]
        sens.append({
            "cost_ratio": cr,
            "products_raised": int((r["price_change"] > 0.001).sum()),
            "products_cut": int((r["price_change"] < -0.001).sum()),
            "products_kept": int((r["price_change"].abs() <= 0.001).sum()),
            "avg_price_change": round(float(r["price_change"].mean()), 4),
            "profit_change": round(float(t["profit_change"]), 4),
            "units_change": round(float(t["units_change"]), 4),
        })
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "pricing_cost_sensitivity.csv", index=False)

    _chart_backtest(by_cat, total, out / "figures", source)
    _chart_profit_curve(rec, out / "figures", source)

    t = total.iloc[0]
    summary = {
        "backtest_rows": int(len(rows)),
        "projected_profit_change": round(float(t["profit_change"]), 4),
        "projected_profit_range": [round(float(t["profit_change_min"]), 4), round(float(t["profit_change_max"]), 4)],
        "projected_revenue_change": round(float(t["revenue_change"]), 4),
        "projected_units_change": round(float(t["units_change"]), 4),
        "recommendations": rec["reason"].value_counts().to_dict(),
        "avg_recommended_change": round(float(rec["price_change"].mean()), 4),
        "assumptions": {"cost_ratio": config.COST_RATIO, "min_margin": config.MIN_MARGIN,
                        "max_price_change": config.MAX_PRICE_CHANGE},
    }
    (out / "pricing_summary.json").write_text(json.dumps(summary, indent=2))
    return {"summary": summary, "backtest": table, "sensitivity": sens, "recommendations": rec[cols]}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _chart_elasticities(est: pd.DataFrame, fig_dir, source: str) -> None:
    e = est.dropna(subset=["beta"]).sort_values("beta", ascending=False).reset_index(drop=True)
    cats = sorted(e["category"].unique())
    color = dict(zip(cats, SERIES))
    fig, ax = plt.subplots(figsize=(9, 0.22 * len(e) + 1.5))
    for i, r in e.iterrows():
        c = color[r["category"]]
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, linewidth=1.2, alpha=0.6)
        ax.plot(r["beta"], i, "o", markersize=6, color=c if r["usable"] else "white",
                markeredgecolor=c, markeredgewidth=1.5)
    for x, label in [(-1, "−1: unit elastic"), (0, "0")]:
        ax.axvline(x, color=AXIS, linewidth=1, zorder=0)
        ax.annotate(label, (x, len(e) - 0.5), xytext=(3, 0), textcoords="offset points",
                    color=INK_2, fontsize=8, va="bottom")
    labels = [f"{str(d).title()[:28]} ({s})" for d, s in zip(e["description"], e.get("product_size", [""] * len(e)))]
    ax.set_yticks(range(len(e)), labels, fontsize=7)
    ax.set_ylim(-1, len(e))
    ax.set_xlabel("Price elasticity (% change in demand for a 1% price rise), 95% interval")
    for cat in cats:
        ax.plot([], [], "o", color=color[cat], label=cat.title())
    legend_row(ax, len(cats))
    style(ax, grid_axis="x")
    head(ax, "How price-sensitive is each product?",
         "Log-log regression per product, store fixed effects, shrunk toward the category mean. "
         "Hollow = not clear enough to act on.", source)
    fig.savefig(fig_dir / "11_elasticity_by_product.png")
    plt.close(fig)


def _chart_backtest(by_cat: pd.DataFrame, total: pd.DataFrame, fig_dir, source: str) -> None:
    t = pd.concat([by_cat, total.assign(segment="All products")], ignore_index=True).iloc[::-1]
    labels = [str(s).title() if s != "All products" else "All products" for s in t["segment"]]
    vals = t["profit_change"].to_numpy() * 100
    lo, hi = t["profit_change_min"].to_numpy() * 100, t["profit_change_max"].to_numpy() * 100
    colors = [INK if s == "All products" else SERIES[0] for s in t["segment"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(labels, vals, color=colors, height=0.55)
    ax.errorbar(vals, range(len(vals)), xerr=[vals - lo, hi - vals], fmt="none", ecolor=INK_2,
                elinewidth=1, capsize=3)
    for i, (v, h) in enumerate(zip(vals, hi)):
        ax.annotate(f"{v:+.1f}%", (max(v, h), i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Projected profit change in hold-out normal weeks (%), whiskers = elasticity 95% interval")
    style(ax, grid_axis="x")
    head(ax, "Projected profit from the recommended regular prices",
         f"Backtest on the last 26 weeks, prices set from earlier data only. Assumes cost = "
         f"{config.COST_RATIO:.0%} of regular price.", source, lift=-16)
    fig.savefig(fig_dir / "14_pricing_backtest.png")
    plt.close(fig)


def _chart_profit_curve(rec: pd.DataFrame, fig_dir, source: str) -> None:
    """Explain the optimizer on one product: profit vs price, with guardrails."""
    # The clearest illustration: an interior optimum (markup rule) with the biggest move.
    pick = rec[rec["usable"] & (rec["reason"] == "markup rule")]
    if pick.empty:
        pick = rec[rec["usable"]]
    if pick.empty:
        return
    r = pick.loc[pick["price_change"].abs().idxmax()]
    rules = Rules()
    base, lo_b, hi_b = r["base_price"], *rules.bounds(r["base_price"])
    cost = rules.cost_ratio * base
    prices = np.linspace(base * 0.7, base * 1.3, 200)

    def profit_index(beta):
        return (prices - cost) * (prices / base) ** beta / (base - cost)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(prices[0], lo_b, color=NEUTRAL, linewidth=0)
    ax.axvspan(hi_b, prices[-1], color=NEUTRAL, linewidth=0)
    ax.fill_between(prices, profit_index(r["ci_low"]), profit_index(r["ci_high"]), color=SERIES[0],
                    alpha=0.15, linewidth=0)
    ax.plot(prices, profit_index(r["beta"]), color=SERIES[0], linewidth=2)
    up = r["recommended_price"] >= base
    for x, label, side in [(base, "current", -1 if up else 1), (r["recommended_price"], "recommended", 1 if up else -1)]:
        y = (x - cost) * (x / base) ** r["beta"] / (base - cost)
        ax.plot(x, y, "o", color=INK, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.annotate(f"{label} ${x:.2f}", (x, y), xytext=(8 * side, 8), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="bottom", color=INK, fontsize=8)
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_xlabel("Regular price ($)")
    ax.set_ylabel("Weekly profit vs today (1.0 = same)")
    style(ax)
    name = str(r["description"]).title()
    gain = (r["recommended_price"] - cost) * (r["recommended_price"] / base) ** r["beta"] / (base - cost) - 1
    head(ax, f"Finding the best price: {name}",
         f"Elasticity {r['beta']:.2f} (band = 95% interval): {r['price_change']:+.0%} price, "
         f"{gain:+.1%} profit. Gray = outside the pricing rules (±{rules.max_change:.0%}).", source)
    fig.savefig(fig_dir / "13_profit_curve_example.png")
    plt.close(fig)
