"""Metrics for the forecasting experiment.

* Regression: MAE, RMSE, R^2 (pooled over all test origins).
* Ranking / emerging-topic detection (computed per origin year, then averaged):
  - Spearman rank correlation between predicted and actual growth.
  - Precision@K: of the K topics predicted to grow most, how many are among
    the K topics that actually grew most (K = top quartile). Because both sets
    have size K, precision@K = recall@K = F1@K.
* Paired cluster bootstrap over topics for the MAE difference between two
  methods (topics are resampled, keeping all of a topic's years together).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def precision_at_k(y_true, score, k: int) -> float:
    """Overlap between the top-k by ``score`` and the top-k by ``y_true``, / k."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    top_true = set(np.argsort(-y_true, kind="stable")[:k])
    top_pred = set(np.argsort(-score, kind="stable")[:k])
    return len(top_true & top_pred) / k


def k_for(n: int, quantile: float = config.EMERGING_QUANTILE) -> int:
    return max(1, int(round(n * (1 - quantile))))


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, feature_set) with regression and ranking metrics."""
    out = []
    for (m, fs), g in preds.groupby(["model", "feature_set"], sort=False):
        per_year = []
        for _, gy in g.groupby("year"):
            k = k_for(len(gy))
            if gy["pred"].nunique() > 1:
                per_year.append((spearmanr(gy["target"], gy["pred"]).statistic,
                                 precision_at_k(gy["target"], gy["pred"], k)))
            else:  # constant prediction carries no ranking information
                per_year.append((np.nan, np.nan))
        per_year = np.array(per_year, dtype=float)
        out.append({
            "model": m, "feature_set": fs,
            "MAE": mae(g["target"], g["pred"]),
            "RMSE": rmse(g["target"], g["pred"]),
            "R2": r2(g["target"], g["pred"]),
            "Spearman": float(np.nanmean(per_year[:, 0])) if not np.all(np.isnan(per_year[:, 0])) else np.nan,
            "Precision@K": float(np.nanmean(per_year[:, 1])) if not np.all(np.isnan(per_year[:, 1])) else np.nan,
            "n_test": len(g),
        })
    return pd.DataFrame(out)


def ranking_scores(df: pd.DataFrame, score_col: str, name: str) -> dict:
    """Ranking metrics for an arbitrary score column (e.g. emergence score)."""
    rhos, precs = [], []
    for _, gy in df.groupby("year"):
        k = k_for(len(gy))
        rhos.append(spearmanr(gy["target"], gy[score_col]).statistic)
        precs.append(precision_at_k(gy["target"], gy[score_col], k))
    return {"model": name, "feature_set": "ranking-only", "MAE": np.nan, "RMSE": np.nan,
            "R2": np.nan, "Spearman": float(np.nanmean(rhos)), "Precision@K": float(np.mean(precs)),
            "n_test": len(df)}


def paired_bootstrap_mae(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000,
                         seed: int = config.RANDOM_SEED) -> dict:
    """Cluster bootstrap (by topic) of MAE(a) - MAE(b). Negative = a is better."""
    m = a.merge(b, on=["topic", "year"], suffixes=("_a", "_b"))
    m["err_a"] = (m["target_a"] - m["pred_a"]).abs()
    m["err_b"] = (m["target_b"] - m["pred_b"]).abs()
    per_topic = m.groupby("topic")[["err_a", "err_b"]].agg(["sum", "count"])
    sa = per_topic[("err_a", "sum")].to_numpy()
    sb = per_topic[("err_b", "sum")].to_numpy()
    n = per_topic[("err_a", "count")].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(sa), len(sa))
        diffs.append(sa[idx].sum() / n[idx].sum() - sb[idx].sum() / n[idx].sum())
    diffs = np.array(diffs)
    point = sa.sum() / n.sum() - sb.sum() / n.sum()
    return {"mae_diff": float(point), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)),
            "p_a_better": float(np.mean(diffs < 0))}


def random_ranking_pvalue(observed_pak: float, group_sizes: list[int], n_sim: int = 20_000,
                          seed: int = config.RANDOM_SEED) -> float:
    """P(mean Precision@K of a random ranking >= observed), by simulation.

    Under a random ranking, hits per origin year follow a hypergeometric
    distribution (population n, K successes, K draws).
    """
    rng = np.random.default_rng(seed)
    sims = np.zeros(n_sim)
    for n in group_sizes:
        k = k_for(n)
        sims += rng.hypergeometric(k, n - k, k, size=n_sim) / k
    sims /= len(group_sizes)
    return float((np.sum(sims >= observed_pak - 1e-12) + 1) / (n_sim + 1))


def sampling_noise_share(c_now, c_next) -> dict:
    """Approximate share of target variance due to Poisson sampling noise.

    For counts drawn from a fixed-rate sample, Var[ln c] ~ 1/c, so the
    one-year log-ratio carries noise variance ~ 1/c_t + 1/c_{t+1}.
    """
    c_now, c_next = np.asarray(c_now, float) + 0.5, np.asarray(c_next, float) + 0.5
    noise_var = np.mean(1 / c_now + 1 / c_next)
    return {"noise_var": float(noise_var),
            "noise_mae_floor": float(np.mean(np.sqrt(2 / np.pi) * np.sqrt(1 / c_now + 1 / c_next)))}
