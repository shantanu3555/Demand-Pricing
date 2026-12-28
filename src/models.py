"""The three ML models, from simplest to strongest.

All share one interface (fit(train) -> self, predict(df) -> array), so the same
walk-forward CV and hold-out code scores baselines and ML models alike.

  Ridge          linear model on log(units). Fast, explainable, but one price
                 effect for every product and no interactions.
  Random Forest  bagging: many deep trees on random subsets, averaged. Learns
                 interactions (ad x display, product x price) without tuning.
  LightGBM       boosting: shallow trees added one at a time, each fixing the
                 previous errors. Usually the strongest on tabular data.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import CATEGORICAL, FEATURES, TARGET

NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


class RidgeModel:
    """Ridge regression on log1p(units).

    The log target turns multiplicative effects (a promo *doubles* sales) into
    additive ones a linear model can fit. Going back with expm1 underestimates
    the mean, so we apply Duan's smearing correction.
    """

    name = "ridge"

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, train: pd.DataFrame) -> "RidgeModel":
        pre = ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ])
        self.pipe_ = Pipeline([("pre", pre), ("ridge", Ridge(alpha=self.alpha))])
        X, y_log = train[FEATURES], np.log1p(train[TARGET].to_numpy())
        self.pipe_.fit(X, y_log)
        self.smear_ = float(np.mean(np.exp(y_log - self.pipe_.predict(X))))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = np.exp(self.pipe_.predict(df[FEATURES])) * self.smear_ - 1
        return np.clip(pred, 0, None)


class RandomForestModel:
    """Random forest on raw units (squared error -> predicts the mean)."""

    name = "random_forest"

    def __init__(self, **params):
        self.params = dict(
            n_estimators=150, min_samples_leaf=10, max_features=0.5,
            max_samples=0.25,  # each tree sees 25% of rows: faster, and more diverse trees
            n_jobs=-1, random_state=config.RANDOM_STATE,
        ) | params

    @staticmethod
    def _X(df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        for col in CATEGORICAL:  # trees only need a consistent integer code
            X[col] = X[col].cat.codes
        return X  # remaining NaNs (early lags) are handled natively by sklearn >= 1.4

    def fit(self, train: pd.DataFrame) -> "RandomForestModel":
        self.model_ = RandomForestRegressor(**self.params).fit(self._X(train), train[TARGET])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model_.predict(self._X(df)), 0, None)


class LightGBMModel:
    """Gradient-boosted trees with a Poisson objective.

    Poisson, because the target is a count and the pricing step needs the
    *expected* demand (the mean). An L1 objective would predict the median.
    """

    DEFAULTS = dict(
        objective="poisson", learning_rate=0.05, n_estimators=600, num_leaves=63,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, n_jobs=-1, random_state=config.RANDOM_STATE, verbose=-1,
    )

    def __init__(self, name: str = "lightgbm", **params):
        self.name = name
        self.params = self.DEFAULTS | params

    def fit(self, train: pd.DataFrame) -> "LightGBMModel":
        self.model_ = lgb.LGBMRegressor(**self.params)
        self.model_.fit(train[FEATURES], train[TARGET], categorical_feature=CATEGORICAL)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model_.predict(df[FEATURES]), 0, None)


ALL = [RidgeModel, RandomForestModel, LightGBMModel]
