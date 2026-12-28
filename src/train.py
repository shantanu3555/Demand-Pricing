"""Final evaluation on the hold-out, model explanations and the Day 2 charts.

The hold-out (last 26 weeks) is scored exactly once, after every modelling
choice has been made on cross-validation. Then the chosen model is refit on
*all* weeks and saved, because the deployed model should learn from the most
recent data too.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import pandas as pd

from . import baselines, config, evaluate
from .features import CATEGORICAL, FEATURE_GROUPS, FEATURE_LABELS, FEATURES, KEYS, TARGET, trainable
from .models import LightGBMModel, RandomForestModel, RidgeModel
from .plots import AXIS, INK, INK_2, NEUTRAL, SERIES, head, legend_row, style
from .tuning import load_best_params

NAMES = {
    "naive_last_week": "Same as last week",
    "moving_avg_4": "4-week average",
    "seasonal_naive_52": "Same week last year",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM (default)",
    "lightgbm_tuned": "LightGBM (tuned)",
}
BASELINE_NAMES = {b.name for b in baselines.ALL}
PRICE_FEATURES = FEATURE_GROUPS["Price"]


def run_holdout(feats: pd.DataFrame, source: str) -> dict:
    out = config.report_dir(source)
    fig_dir = out / "figures"
    dev, test = evaluate.split_holdout(feats)
    train, test_rows = trainable(dev), trainable(test)
    y = test_rows[TARGET].to_numpy()

    candidates = [b() for b in baselines.ALL] + [
        RidgeModel(), RandomForestModel(), LightGBMModel(),
        LightGBMModel(name="lightgbm_tuned", **load_best_params(source)),
    ]
    preds, rows = {}, []
    for model in candidates:
        print(f"  fitting {model.name} ...", flush=True)
        preds[model.name] = model.fit(train).predict(test_rows)
        rows.append({"model": model.name, **evaluate.metrics(y, preds[model.name])})
        if model.name == "lightgbm_tuned":
            tuned = model
    table = pd.DataFrame(rows).sort_values("wmape").reset_index(drop=True)
    table.to_csv(out / "holdout_results.csv", index=False)

    # Where does each model win or lose?
    promo = test_rows["any_promo"].to_numpy() == 1
    segments = [("Promotion weeks", promo), ("Normal weeks", ~promo)]
    segments += [(c.title(), (test_rows["category"] == c).to_numpy()) for c in sorted(test_rows["category"].unique())]
    seg = pd.DataFrame([
        {"model": name, "segment": label, "rows": int(mask.sum()), **evaluate.metrics(y[mask], p[mask])}
        for name, p in preds.items() for label, mask in segments
    ])
    seg.to_csv(out / "holdout_segments.csv", index=False)

    best_baseline = table[table["model"].isin(BASELINE_NAMES)].iloc[0]["model"]
    keep = test_rows[KEYS + ["week", "week_idx", "category", "any_promo", TARGET]].copy()
    for name, p in preds.items():
        keep[f"pred_{name}"] = p
    keep.to_parquet(out / "holdout_predictions.parquet", index=False)

    shap_summary = _explain(tuned, test_rows, fig_dir, source)
    _chart_comparison(table, fig_dir, source)
    _chart_segments(seg, best_baseline, fig_dir, source)
    _chart_example(keep, best_baseline, fig_dir, source)

    # Refit on every week (dev + hold-out) for use in pricing and the app.
    final = LightGBMModel(name="lightgbm_tuned", **tuned.params).fit(trainable(feats))
    model_dir = config.MODELS / source
    model_dir.mkdir(parents=True, exist_ok=True)
    final.model_.booster_.save_model(str(model_dir / "lightgbm_tuned.txt"))
    (model_dir / "model_info.json").write_text(json.dumps({
        "features": FEATURES, "categorical": CATEGORICAL, "params": tuned.params,
        "trained_on_weeks": [int(feats["week_idx"].min()), int(feats["week_idx"].max())],
    }, indent=2, default=str))

    best_ml = table[~table["model"].isin(BASELINE_NAMES)].iloc[0]
    base_row = table[table["model"] == best_baseline].iloc[0]
    summary = {
        "best_model": best_ml["model"],
        "best_model_wmape": round(float(best_ml["wmape"]), 4),
        "best_baseline": best_baseline,
        "best_baseline_wmape": round(float(base_row["wmape"]), 4),
        "relative_error_reduction": round(float(1 - best_ml["wmape"] / base_row["wmape"]), 4),
        "holdout_weeks": [int(test["week_idx"].min()), int(test["week_idx"].max())],
        "holdout_rows": int(len(test_rows)),
        "shap_share_by_group": shap_summary,
    }
    (out / "holdout_summary.json").write_text(json.dumps(summary, indent=2))
    return {"table": table, "segments": seg, "summary": summary}


def redraw_charts(source: str) -> None:
    """Re-render the comparison charts from saved hold-out results (no refitting)."""
    out = config.report_dir(source)
    fig_dir = out / "figures"
    table = pd.read_csv(out / "holdout_results.csv")
    seg = pd.read_csv(out / "holdout_segments.csv")
    pred = pd.read_parquet(out / "holdout_predictions.parquet")
    best_baseline = json.loads((out / "holdout_summary.json").read_text())["best_baseline"]
    _chart_comparison(table, fig_dir, source)
    _chart_segments(seg, best_baseline, fig_dir, source)
    _chart_example(pred, best_baseline, fig_dir, source)


# ---------------------------------------------------------------------------
# Explanations (SHAP via LightGBM's built-in TreeSHAP)
# ---------------------------------------------------------------------------
def _explain(model: LightGBMModel, rows: pd.DataFrame, fig_dir, source: str) -> dict:
    sample = rows.sample(min(5000, len(rows)), random_state=config.RANDOM_STATE)
    contrib = model.model_.predict(sample[FEATURES], pred_contrib=True)[:, :-1]  # last col = base value
    shap = pd.DataFrame(contrib, columns=FEATURES, index=sample.index)
    log_space = model.params["objective"] in ("poisson", "tweedie")

    importance = shap.abs().mean().sort_values(ascending=False)
    importance.rename("mean_abs_shap").to_csv(fig_dir.parent / "shap_importance.csv")
    group_abs = {g: shap[cols].sum(axis=1).abs().mean() for g, cols in FEATURE_GROUPS.items()}
    total = sum(group_abs.values())
    group_share = {g: round(float(v / total), 3) for g, v in sorted(group_abs.items(), key=lambda kv: -kv[1])}

    # Top features
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([FEATURE_LABELS.get(f, f) for f in top.index], top.values, color=SERIES[0], height=0.6)
    for i, v in enumerate(top.values):
        ax.annotate(f"{v:.2f}", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=8)
    ax.set_xlabel("Mean |SHAP value|" + (" (log-demand units)" if log_space else " (units)"))
    style(ax, grid_axis="x")
    head(ax, "What drives the forecast: top 12 features",
         "Average size of each feature's push on the prediction, 5,000 hold-out rows.", source, lift=-16)
    fig.savefig(fig_dir / "09_shap_importance.png")
    plt.close(fig)

    # Learned price response: all price features combined, as a sales multiplier.
    price_effect = shap[PRICE_FEATURES].sum(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    yvals = np.exp(price_effect) if log_space else price_effect
    ax.scatter(sample["discount_pct"] * 100, yvals, s=10, color=SERIES[0], alpha=0.25, linewidths=0)
    ax.axhline(1 if log_space else 0, color=AXIS, linewidth=1)
    ax.set_xlabel("Discount off regular price (%)")
    ax.set_ylabel("Sales multiplier from price" if log_space else "Units added by price")
    style(ax)
    head(ax, "The model learned: bigger discounts, more sales",
         "Combined SHAP effect of all price features. Spread = different products react differently.",
         source, lift=-16)
    fig.savefig(fig_dir / "10_shap_price_effect.png")
    plt.close(fig)
    return group_share


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _chart_comparison(table: pd.DataFrame, fig_dir, source: str) -> None:
    t = table.iloc[::-1]
    colors = [AXIS if m in BASELINE_NAMES else SERIES[0] for m in t["model"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([NAMES.get(m, m) for m in t["model"]], t["wmape"] * 100, color=colors, height=0.6)
    for i, v in enumerate(t["wmape"] * 100):
        ax.annotate(f"{v:.1f}%", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)
    ax.set_xlabel("WMAPE on the 26-week hold-out (%), lower is better")
    ax.legend(handles=[Patch(color=AXIS, label="Simple baseline"), Patch(color=SERIES[0], label="ML model")],
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, borderaxespad=0.3)
    style(ax, grid_axis="x")
    head(ax, "Forecast error by model", "Scored once on the last 26 weeks, never used for training or tuning.", source)
    fig.savefig(fig_dir / "06_model_comparison.png")
    plt.close(fig)


def _chart_segments(seg: pd.DataFrame, best_baseline: str, fig_dir, source: str) -> None:
    groups = ["Promotion weeks", "Normal weeks"]
    models = [best_baseline, "lightgbm_tuned"]
    x = np.arange(len(groups))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (m, color) in enumerate(zip(models, [AXIS, SERIES[0]])):  # same colors as the comparison chart
        vals = [seg[(seg["model"] == m) & (seg["segment"] == g)]["wmape"].iloc[0] * 100 for g in groups]
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), vals, width, color=color, label=NAMES.get(m, m))
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, groups)
    ax.set_ylabel("WMAPE (%)")
    legend_row(ax, 2)
    style(ax)
    head(ax, "ML helps most when there's a promotion",
         "Hold-out error split by week type. Baselines can't see promotions coming.", source)
    fig.savefig(fig_dir / "07_promo_vs_normal.png")
    plt.close(fig)


def _chart_example(pred: pd.DataFrame, best_baseline: str, fig_dir, source: str) -> None:
    """One busy store-product: actual vs forecasts, promotion weeks shaded."""
    stats = pred.groupby(KEYS, observed=True).agg(units=(TARGET, "sum"), promos=("any_promo", "sum"), n=(TARGET, "size"))
    stats = stats[(stats["n"] >= 24) & (stats["promos"] >= 4)]
    key = stats.sort_values("units", ascending=False).index[0]
    s = pred.set_index(KEYS).loc[key].sort_values("week")

    fig, ax = plt.subplots(figsize=(10, 4))
    for wk in s.loc[s["any_promo"] == 1, "week"]:
        ax.axvspan(wk - pd.Timedelta(days=3.5), wk + pd.Timedelta(days=3.5), color=NEUTRAL, linewidth=0)
    ax.plot(s["week"], s[TARGET], color=INK, linewidth=1.8, marker="o", markersize=4, label="Actual")
    ax.plot(s["week"], s["pred_lightgbm_tuned"], color=SERIES[0], linewidth=1.8, label=NAMES["lightgbm_tuned"])
    ax.plot(s["week"], s[f"pred_{best_baseline}"], color=SERIES[1], linewidth=1.6, linestyle="--",
            label=NAMES.get(best_baseline, best_baseline))
    ax.set_ylabel("Units per week")
    legend_row(ax, 3)
    style(ax)
    cat = str(s["category"].iloc[0]).title()
    head(ax, f"Hold-out forecast for one store-product ({cat})",
         "Gray bands = promotion weeks. The baseline reacts a week late; the model knows the promotion is planned.",
         source)
    fig.savefig(fig_dir / "08_forecast_example.png")
    plt.close(fig)
