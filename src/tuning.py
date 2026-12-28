"""Hyperparameter tuning for LightGBM with Optuna.

* TPE sampler: learns which regions of the search space score well and samples
  there more, instead of a blind grid.
* Median pruner: a trial whose first fold is already worse than the median of
  earlier trials is stopped early, so the budget goes to promising settings.
* Tuned on the two most recent CV folds (closest to the future we care about),
  then re-scored on all four folds for a fair comparison. The hold-out is
  never used here.
"""
from __future__ import annotations

import json

import numpy as np
import optuna
import pandas as pd

from . import config, evaluate
from .features import TARGET
from .models import LightGBMModel


def tune(dev: pd.DataFrame, folds: list[evaluate.Fold], n_trials: int, source: str) -> dict:
    tune_folds = folds[-2:]
    frames = [evaluate.fold_frames(dev, f) for f in tune_folds]

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            objective=trial.suggest_categorical("objective", ["poisson", "tweedie", "regression"]),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            n_estimators=trial.suggest_int("n_estimators", 200, 1200, step=100),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
        scores = []
        for step, (train, val) in enumerate(frames):
            model = LightGBMModel(**params).fit(train)
            scores.append(evaluate.metrics(val[TARGET].to_numpy(), model.predict(val))["wmape"])
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = config.report_dir(source)
    # Stored in SQLite: running `tune` again adds trials to the same study, so an
    # interrupted run loses nothing. Delete optuna.db to start from scratch.
    study = optuna.create_study(
        study_name="lightgbm",
        storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    if not study.trials:
        # Start from the defaults, so the tuned model can never be worse than them on these folds.
        d = LightGBMModel.DEFAULTS
        study.enqueue_trial({k: d[k] for k in ["objective", "learning_rate", "n_estimators", "num_leaves",
                                               "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"]})
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    study.optimize(
        objective, n_trials=n_trials, show_progress_bar=False,
        callbacks=[lambda s, t: print(f"  trial {t.number:>3}  {t.state.name:<8} "
                                      f"WMAPE {t.value if t.value is not None else float('nan'):.4f}  "
                                      f"best {s.best_value:.4f}", flush=True)],
    )
    print(f"  {done} trials were already stored; study now has {len(study.trials)}.")

    trials = study.trials_dataframe(attrs=("number", "value", "state", "params"))
    trials.to_csv(out / "tuning_trials.csv", index=False)
    result = {
        "best_wmape_tuning_folds": round(study.best_value, 4),
        "default_wmape_tuning_folds": round(study.trials[0].value, 4),
        "best_params": study.best_params,
        "trials": len(study.trials),
        "pruned": int(sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)),
        "tuning_folds": [f.name for f in tune_folds],
    }
    config.MODELS.mkdir(parents=True, exist_ok=True)
    (out / "best_params.json").write_text(json.dumps(result, indent=2))
    return result


def load_best_params(source: str) -> dict:
    path = config.report_dir(source) / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.cli tune --source {source}")
    return json.loads(path.read_text())["best_params"]
