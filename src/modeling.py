"""Forecasting future topic growth with rolling-origin temporal evaluation.

Task
----
For every topic and origin year t, predict y = ln share(t+h) - ln share(t),
i.e. whether the topic will gain or lose share of AI research in the next h
years, using only information available at the end of year t.

Temporal evaluation (expanding window)
--------------------------------------
For each test origin t: train on all rows with origin <= t - h (their targets
are observed by year t), then predict the rows with origin == t. No random
splitting is used anywhere, so no future information enters training.

Baselines
---------
* ``no_change``: y_hat = 0 (share stays constant - persistence of level).
* ``momentum``: y_hat = last observed one-year growth (persistence of growth).
* ``trend3``: y_hat = mean one-year growth over the last 3 years.
* ``train_mean``: y_hat = mean target of the training rows.
* ``count_rank`` (ranking only): rank topics by current publication count.

Models: Ridge regression, Random Forest, HistGradientBoosting - each with a
count-only ("temporal") feature set and a "temporal + semantic" feature set.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.temporal_features import SEMANTIC_FEATURES, TEMPORAL_FEATURES  # noqa: E402

FEATURE_SETS = {
    "temporal": TEMPORAL_FEATURES,
    "temporal+semantic": TEMPORAL_FEATURES + SEMANTIC_FEATURES,
}


def get_models(seed: int = config.RANDOM_SEED) -> dict:
    """Fixed, conservative hyper-parameters (no tuning on test data)."""
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                                      RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                            max_features=0.5, random_state=seed,
                                                            n_jobs=-1)),
        "HistGradientBoosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=seed)),
    }


def baseline_predictions(test: pd.DataFrame, train: pd.DataFrame, kind: str = "share") -> dict:
    """Predictions of the simple baselines for the test rows."""
    g1 = "share_growth_1" if kind == "share" else "growth_1"
    trend = (test["share_growth_mean3"] if kind == "share"
             else test["growth_2"] / 2)
    return {
        "no_change": np.zeros(len(test)),
        "momentum": test[g1].fillna(0).to_numpy(),
        "trend3": trend.fillna(0).to_numpy(),
        "train_mean": np.full(len(test), train["target"].mean()),
    }


def rolling_origin_forecast(table: pd.DataFrame, test_origins: list[int],
                            horizon: int = config.HORIZON, kind: str = "share",
                            first_origin: int | None = None,
                            feature_sets: dict | None = None) -> pd.DataFrame:
    """Run the expanding-window experiment. Returns long-format predictions."""
    feature_sets = feature_sets or FEATURE_SETS
    first_origin = first_origin or (config.START_YEAR + config.MIN_HISTORY - 1)
    data = table[(table["year"] >= first_origin) & table["target"].notna()].copy()
    rows = []
    for t in test_origins:
        train = data[data["year"] <= t - horizon]
        test = data[data["year"] == t]
        if train.empty or test.empty:
            continue
        base = {"topic": test["topic"].to_numpy(), "year": t, "target": test["target"].to_numpy(),
                "n_train": len(train)}
        for name, pred in baseline_predictions(test, train, kind).items():
            rows.append(pd.DataFrame({**base, "model": name, "feature_set": "baseline",
                                      "pred": pred}))
        for fs_name, cols in feature_sets.items():
            for m_name, model in get_models().items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(train[cols], train["target"])
                    pred = model.predict(test[cols])
                rows.append(pd.DataFrame({**base, "model": m_name, "feature_set": fs_name,
                                          "pred": pred}))
    return pd.concat(rows, ignore_index=True)


def fit_final(table: pd.DataFrame, model_name: str, cols: list[str], last_origin: int):
    """Fit a model on every row with origin <= last_origin (for interpretation)."""
    data = table[(table["year"] <= last_origin) & table["target"].notna()
                 & (table["year"] >= config.START_YEAR + config.MIN_HISTORY - 1)]
    model = get_models()[model_name]
    model.fit(data[cols], data["target"])
    return model, data
