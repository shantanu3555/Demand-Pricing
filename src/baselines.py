"""Simple forecasts every ML model has to beat.

If a tuned LightGBM can't beat "same as last week", it isn't adding value.
None of these use price or promotions, so they should struggle on promo weeks.
That gap is what the ML models in Day 2 are meant to close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TARGET


class _Baseline:
    name = "baseline"
    columns: list[str] = []  # tried in order; first non-missing value wins

    def fit(self, train: pd.DataFrame) -> "_Baseline":
        self.fallback_ = float(train[TARGET].mean())  # used only if a series has no history yet
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = pd.Series(np.nan, index=df.index)
        for col in self.columns + ["mean_to_date"]:
            pred = pred.fillna(df[col])
        return pred.fillna(self.fallback_).to_numpy()


class LastWeek(_Baseline):
    """Naive: next week sells what this week sold."""
    name = "naive_last_week"
    columns = ["units_lag_1", "roll_mean_4"]


class MovingAverage4(_Baseline):
    """Average of the last 4 weeks: smoother, ignores one-off spikes."""
    name = "moving_avg_4"
    columns = ["roll_mean_4"]


class SeasonalNaive(_Baseline):
    """Same week last year: captures seasonality, nothing else."""
    name = "seasonal_naive_52"
    columns = ["units_lag_52", "roll_mean_4"]


ALL = [LastWeek, MovingAverage4, SeasonalNaive]
