"""Transparent, configurable Emergence Score.

For a reference year T and a recent window of W years (T-W+1 .. T), each topic
gets four components computed ONLY from years <= T:

1. ``recent_growth``  - average annual log growth of the topic's *share* of all
   papers over the window: (ln s_T - ln s_{T-W}) / W.
2. ``share_change``   - ln(mean share in window / mean share before window).
3. ``consistency``    - fraction of window years with positive share growth
   (guards against one-off spikes).
4. ``recent_volume``  - ln(1 + papers in the window) (guards against tiny,
   noisy topics looking "explosive").

Each component is converted to a percentile rank across topics (0-1) so that
units do not matter, then combined with the weights in
``config.EMERGENCE_WEIGHTS``. The score is 0-100. It is a heuristic ranking
tool, not a probability; its usefulness as an early-warning signal is tested
in the forecasting experiment (src/modeling.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SMOOTH = 0.5


def emergence_components(counts: pd.DataFrame, totals: pd.Series, year: int,
                         window: int = config.RECENT_WINDOW) -> pd.DataFrame:
    """Raw (un-ranked) emergence components for every topic at ``year``."""
    years = [y for y in counts.columns if y <= year]
    if len(years) < window + 1:
        raise ValueError(f"need at least {window + 1} years of history before {year}")
    c = counts[years].astype(float)
    tot = totals.reindex(years).astype(float)
    share = c.div(tot, axis=1)
    log_s = np.log(share + SMOOTH / tot.values)

    recent = years[-window:]
    hist = years[:-window]
    start = years[-window - 1]
    sg = log_s.diff(axis=1)[recent]
    comp = pd.DataFrame({
        "recent_growth": (log_s[year] - log_s[start]) / window,
        "share_change": np.log((share[recent].mean(axis=1) + 1e-9)
                               / (share[hist].mean(axis=1) + 1e-9)),
        "consistency": (sg > 0).mean(axis=1),
        "recent_volume": np.log1p(c[recent].sum(axis=1)),
    })
    comp.index.name = "topic"
    return comp


def emergence_score(counts: pd.DataFrame, totals: pd.Series, year: int,
                    window: int = config.RECENT_WINDOW,
                    weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Components, their percentile ranks, and the weighted 0-100 score."""
    weights = weights or config.EMERGENCE_WEIGHTS
    if abs(sum(weights.values()) - 1) > 1e-6:
        raise ValueError("emergence weights must sum to 1")
    comp = emergence_components(counts, totals, year, window)
    ranks = comp.rank(pct=True)
    score = sum(ranks[k] * w for k, w in weights.items()) * 100
    out = comp.join(ranks.add_suffix("_pct"))
    out["emergence_score"] = score.round(2)
    out["rank"] = out["emergence_score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("emergence_score", ascending=False)
