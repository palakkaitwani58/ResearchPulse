"""Topic time series and leakage-safe temporal features.

Conventions
-----------
* ``counts``: DataFrame, index = topic id, columns = consecutive years, values
  = number of sampled papers assigned to the topic in that year.
* ``totals``: Series, index = year, number of sampled papers in that year
  (all topics).
* A feature row for (topic, origin year t) only uses columns <= t. This is
  guaranteed by construction: every feature is a function of the history
  ``counts.loc[:, :t]`` (implemented with backward-looking shifts/rolling
  windows), and is unit-tested in ``tests/test_temporal_features.py``.

Share (topic count / all papers that year) is used alongside raw counts
because the whole AI field grows ~5x over the study period; share growth
isolates topic-specific momentum from field-wide growth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMOOTH = 0.5  # additive smoothing so log(0) never occurs

TEMPORAL_FEATURES = [
    "log_count", "log_share", "growth_1", "growth_2", "share_growth_1", "share_growth_2",
    "share_growth_mean3", "acceleration", "volatility3", "recent_vs_hist", "log_cum_count",
    "topic_age",
]
SEMANTIC_FEATURES = ["novelty", "cohesion", "oa_diversity", "neighbor_share_growth"]


def count_matrix(topics: pd.Series, years: pd.Series, all_topics, all_years) -> pd.DataFrame:
    """Topic x year count matrix with zeros for empty cells."""
    ct = pd.crosstab(topics, years)
    return ct.reindex(index=list(all_topics), columns=list(all_years), fill_value=0)


def log_growth(curr, prev):
    """Smoothed log growth ln((curr+s)/(prev+s))."""
    return np.log((np.asarray(curr, float) + SMOOTH) / (np.asarray(prev, float) + SMOOTH))


def topic_year_features(counts: pd.DataFrame, totals: pd.Series,
                        age_threshold: int = 5) -> pd.DataFrame:
    """Long table of backward-looking temporal features for every (topic, year)."""
    years = list(counts.columns)
    c = counts.astype(float)
    share = c.div(totals.reindex(years).astype(float), axis=1)
    log_c = np.log(c + SMOOTH)
    log_s = np.log(share + SMOOTH / totals.reindex(years).astype(float).values)

    g1 = log_c - log_c.shift(1, axis=1)
    sg1 = log_s - log_s.shift(1, axis=1)
    feats = {
        "count": c,
        "log_count": log_c,
        "share": share,
        "log_share": log_s,
        "growth_1": g1,
        "growth_2": log_c - log_c.shift(2, axis=1),
        "share_growth_1": sg1,
        "share_growth_2": log_s - log_s.shift(2, axis=1),
        "share_growth_mean3": sg1.T.rolling(3, min_periods=2).mean().T,
        "acceleration": sg1 - sg1.shift(1, axis=1),
        "volatility3": sg1.T.rolling(3, min_periods=2).std().T,
        # recent year vs. mean share of all previous years (expanding)
        "recent_vs_hist": log_s - np.log(share.T.expanding().mean().shift(1).T
                                         + SMOOTH / totals.reindex(years).astype(float).values),
        "log_cum_count": np.log1p(c.T.cumsum().T),
    }
    # topic age: years since the topic first reached `age_threshold` papers
    # (left-censored at the first study year)
    reached = (c >= age_threshold)
    first = reached.T.cumsum().T.gt(0)
    age = first.T.cumsum().T - 1
    feats["topic_age"] = age.where(first, -1).astype(float)

    long = []
    for name, frame in feats.items():
        s = frame.stack(future_stack=True)
        s.name = name
        long.append(s)
    out = pd.concat(long, axis=1)
    out.index.names = ["topic", "year"]
    return out.reset_index()


def add_target(features: pd.DataFrame, counts: pd.DataFrame, totals: pd.Series,
               horizon: int = 1, kind: str = "share") -> pd.DataFrame:
    """Attach the forecasting target for origin year t.

    kind="share": y = ln share(t+h) - ln share(t)   (relative / topic-specific growth)
    kind="count": y = ln count(t+h) - ln count(t)   (absolute growth)
    The target is NaN where t+h is beyond the data.
    """
    years = list(counts.columns)
    c = counts.astype(float)
    if kind == "share":
        tot = totals.reindex(years).astype(float)
        val = np.log(c.div(tot, axis=1) + SMOOTH / tot.values)
    elif kind == "count":
        val = np.log(c + SMOOTH)
    else:
        raise ValueError(f"unknown target kind {kind!r}")
    fut = val.shift(-horizon, axis=1) - val
    y = fut.stack(future_stack=True).rename("target").reset_index()
    y.columns = ["topic", "year", "target"]
    return features.merge(y, on=["topic", "year"], how="left")


def neighbor_feature(features: pd.DataFrame, neighbors: dict[int, list[int]],
                     column: str = "share_growth_1",
                     name: str = "neighbor_share_growth") -> pd.DataFrame:
    """Mean of ``column`` over each topic's semantic nearest neighbours, same year."""
    piv = features.pivot(index="topic", columns="year", values=column)
    rows = []
    for t, nbrs in neighbors.items():
        rows.append(piv.loc[nbrs].mean(axis=0).rename(t))
    nb = pd.DataFrame(rows)
    nb.index.name = "topic"
    long = nb.stack(future_stack=True).rename(name).reset_index()
    return features.merge(long, on=["topic", "year"], how="left")
