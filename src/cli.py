"""Command line entry point.

Day 1
    python -m src.cli prepare   --source real   # load + clean -> data/processed
    python -m src.cli eda       --source real   # charts + summary -> reports/<source>/
    python -m src.cli baselines --source real   # walk-forward CV of the simple forecasts
Day 2
    python -m src.cli models    --source real   # walk-forward CV: baselines + Ridge, RF, LightGBM
    python -m src.cli tune      --source real --trials 40   # Optuna on LightGBM
    python -m src.cli holdout   --source real   # final score on the last 26 weeks + SHAP + charts
    python -m src.cli charts    --source real   # redraw comparison charts from saved results
Day 3
    python -m src.cli elasticity --source real  # price elasticity per product (+ check vs LightGBM)
    python -m src.cli pricing    --source real  # recommended prices, profit backtest, cost sensitivity
Day 4
    python -m src.cli app-data   --source real  # weekly forecast index for the dashboard (app.py)

Use --source synthetic to run everything on generated test data.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import baselines, config, data, eda, evaluate, models
from .features import build_features

FMT = {"display.float_format": "{:.3f}".format, "display.width": 140}


def _dev_and_folds(source: str):
    feats = build_features(data.load_processed(source))
    dev, _ = evaluate.split_holdout(feats)  # the hold-out stays untouched
    return feats, dev, evaluate.walk_forward_folds(dev)


def _run_cv(makers, dev, folds) -> pd.DataFrame:
    parts = []
    for make in makers:
        t = time.time()
        part = evaluate.cross_validate(make, dev, folds)
        print(f"  {part['model'].iloc[0]:<20} WMAPE {part['wmape'].mean():.3f}   ({time.time() - t:.0f}s)", flush=True)
        parts.append(part)
    return pd.concat(parts)


def _save_cv(cv: pd.DataFrame, source: str, name: str) -> None:
    out = config.report_dir(source)
    cv.to_csv(out / f"{name}_cv_folds.csv", index=False)
    table = evaluate.summarize(cv)
    table.to_csv(out / f"{name}_cv_summary.csv", index=False)
    with pd.option_context(*[x for kv in FMT.items() for x in kv]):
        print(table.to_string(index=False))


def cmd_prepare(args) -> None:
    df = data.prepare(args.source)
    log = json.loads((config.report_dir(args.source) / "cleaning_log.json").read_text())
    print(f"Saved {len(df):,} rows to {config.processed_path(args.source)}")
    print(json.dumps(log, indent=2))


def cmd_eda(args) -> None:
    summary = eda.run(data.load_processed(args.source), args.source)
    print(json.dumps(summary, indent=2))
    print(f"Charts in {config.report_dir(args.source) / 'figures'}")


def cmd_baselines(args) -> None:
    _, dev, folds = _dev_and_folds(args.source)
    for f in folds:
        print(f"  {f.name}: train <= {f.train_end}, validate {f.val_start}-{f.val_end}")
    _save_cv(_run_cv(baselines.ALL, dev, folds), args.source, "baselines")


def cmd_models(args) -> None:
    _, dev, folds = _dev_and_folds(args.source)
    _save_cv(_run_cv(baselines.ALL + models.ALL, dev, folds), args.source, "models")


def cmd_tune(args) -> None:
    from .tuning import tune

    _, dev, folds = _dev_and_folds(args.source)
    t = time.time()
    result = tune(dev, folds, args.trials, args.source)
    print(json.dumps(result, indent=2))
    print(f"Tuning took {time.time() - t:.0f}s. Re-scoring the tuned model on all 4 folds:")

    tuned = _run_cv([lambda: models.LightGBMModel(name="lightgbm_tuned", **result["best_params"])], dev, folds)
    path = config.report_dir(args.source) / "models_cv_folds.csv"
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(previous):
        previous = previous[previous["model"] != "lightgbm_tuned"]
    _save_cv(pd.concat([previous, tuned]), args.source, "models")


def cmd_holdout(args) -> None:
    from .train import run_holdout

    feats = build_features(data.load_processed(args.source))
    result = run_holdout(feats, args.source)
    with pd.option_context(*[x for kv in FMT.items() for x in kv]):
        print(result["table"].to_string(index=False))
        seg = result["segments"].pivot(index="segment", columns="model", values="wmape")
        print("\nWMAPE by segment:\n" + seg.to_string())
    print(json.dumps(result["summary"], indent=2))


def cmd_elasticity(args) -> None:
    from .optimize import run_elasticity

    summary = run_elasticity(build_features(data.load_processed(args.source)), args.source)
    print(json.dumps(summary, indent=2))


def cmd_pricing(args) -> None:
    from .optimize import run_pricing

    result = run_pricing(build_features(data.load_processed(args.source)), args.source)
    with pd.option_context(*[x for kv in FMT.items() for x in kv]):
        print(result["backtest"][["segment", "units_change", "revenue_change", "profit_change",
                                  "profit_change_min", "profit_change_max"]].to_string(index=False))
        print("\nCost-ratio sensitivity:\n" + result["sensitivity"].to_string(index=False))
    print(json.dumps(result["summary"], indent=2))


def cmd_charts(args) -> None:
    from .train import redraw_charts

    redraw_charts(args.source)
    print(f"Charts redrawn in {config.report_dir(args.source) / 'figures'}")


def cmd_app_data(args) -> None:
    from .dashboard import FORECAST_FILE, build_forecast_index

    index = build_forecast_index(args.source)
    print(f"Saved {len(index):,} rows to {config.report_dir(args.source) / FORECAST_FILE}")


COMMANDS = {
    "prepare": cmd_prepare, "eda": cmd_eda, "baselines": cmd_baselines,
    "models": cmd_models, "tune": cmd_tune, "holdout": cmd_holdout, "charts": cmd_charts,
    "elasticity": cmd_elasticity, "pricing": cmd_pricing, "app-data": cmd_app_data,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("--source", choices=config.SOURCES, default="real")
    ap.add_argument("--trials", type=int, default=40, help="Optuna trials (tune only)")
    args = ap.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
