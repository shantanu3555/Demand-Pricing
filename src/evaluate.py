"""Metrics and time-based validation.

Random K-fold would let the model train on next month to predict last month.
Instead:
  * hold-out: the last TEST_WEEKS weeks, scored once at the very end;
  * walk-forward CV on the weeks before that: train on everything up to a
    point, validate on the next quarter, move forward, repeat.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from . import config
from .features import TARGET, trainable


class Forecaster(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> "Forecaster": ...
    def predict(self, df: pd.DataFrame) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """MAE/RMSE in units; WMAPE and bias as a share of total units sold.

    WMAPE (sum|error| / sum actual) is the retail standard: unlike MAPE it does
    not blow up on weeks that sold 0 or 1 units, and it weights big sellers more.
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    total = np.abs(y).sum()
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "wmape": float(np.abs(err).sum() / total) if total else float("nan"),
        "bias": float(err.sum() / total) if total else float("nan"),
    }


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fold:
    name: str
    train_end: int   # last week_idx used for training (inclusive)
    val_start: int
    val_end: int     # inclusive


def holdout_start(df: pd.DataFrame, test_weeks: int = config.TEST_WEEKS) -> int:
    return int(df["week_idx"].max()) - test_weeks + 1


def split_holdout(df: pd.DataFrame, test_weeks: int = config.TEST_WEEKS) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = holdout_start(df, test_weeks)
    return df[df["week_idx"] < start], df[df["week_idx"] >= start]


def walk_forward_folds(
    dev: pd.DataFrame, n_folds: int = config.CV_FOLDS, fold_weeks: int = config.CV_FOLD_WEEKS
) -> list[Fold]:
    last = int(dev["week_idx"].max())
    first_val = last - n_folds * fold_weeks + 1
    if first_val <= int(dev["week_idx"].min()) + 52:
        raise ValueError("Not enough history for the requested folds (need > 1 year of training data).")
    folds = []
    for k in range(n_folds):
        start = first_val + k * fold_weeks
        folds.append(Fold(f"fold_{k + 1}", start - 1, start, start + fold_weeks - 1))
    return folds


# ---------------------------------------------------------------------------
# Running a model through CV
# ---------------------------------------------------------------------------
def fold_frames(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) rows for one fold: observed weeks only."""
    train = trainable(df[df["week_idx"] <= fold.train_end])
    val = trainable(df[(df["week_idx"] >= fold.val_start) & (df["week_idx"] <= fold.val_end)])
    return train, val


def cross_validate(
    make_model: Callable[[], Forecaster], df: pd.DataFrame, folds: list[Fold]
) -> pd.DataFrame:
    """Fit a fresh model per fold; return one row of metrics per fold."""
    rows = []
    for fold in folds:
        train, val = fold_frames(df, fold)
        model = make_model().fit(train)
        rows.append({"model": model.name, "fold": fold.name, "rows": len(val),
                     **metrics(val[TARGET].to_numpy(), model.predict(val))})
    return pd.DataFrame(rows)


def summarize(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across folds, best model first."""
    agg = cv.groupby("model")[["wmape", "mae", "rmse", "bias"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.sort_values("wmape_mean").reset_index()
