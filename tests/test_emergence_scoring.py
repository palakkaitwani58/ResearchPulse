import numpy as np
import pandas as pd
import pytest

from src.emergence_scoring import emergence_components, emergence_score
from src.evaluation import mae, paired_bootstrap_mae, precision_at_k, r2, rmse

YEARS = list(range(2013, 2021))


def _counts():
    growing = [5, 6, 8, 10, 14, 20, 30, 45]
    flat = [30] * 8
    declining = [40, 38, 35, 30, 25, 20, 15, 10]
    tiny_spike = [0, 0, 0, 0, 0, 0, 0, 3]
    counts = pd.DataFrame([growing, flat, declining, tiny_spike], columns=YEARS)
    totals = pd.Series([200] * 8, index=YEARS)
    return counts, totals


def test_growing_topic_ranks_first_declining_last():
    counts, totals = _counts()
    s = emergence_score(counts, totals, 2020)
    assert s.index[0] == 0
    assert s.loc[2, "emergence_score"] == s["emergence_score"].min()
    assert s["emergence_score"].between(0, 100).all()


def test_volume_component_penalises_tiny_topics():
    counts, totals = _counts()
    c = emergence_components(counts, totals, 2020)
    assert c.loc[3, "recent_volume"] < c.loc[0, "recent_volume"]


def test_score_ignores_future_years():
    counts, totals = _counts()
    a = emergence_score(counts, totals, 2018)
    c2 = counts.copy()
    c2.loc[:, [2019, 2020]] = 0
    b = emergence_score(c2, totals, 2018)
    pd.testing.assert_series_equal(a["emergence_score"], b["emergence_score"])


def test_weights_must_sum_to_one():
    counts, totals = _counts()
    with pytest.raises(ValueError):
        emergence_score(counts, totals, 2020, weights={"recent_growth": 0.5})


def test_needs_enough_history():
    counts, totals = _counts()
    with pytest.raises(ValueError):
        emergence_score(counts, totals, 2014)


def test_metrics():
    y, p = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 4.0])
    assert mae(y, p) == pytest.approx(2 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(4 / 3))
    assert r2(y, y) == pytest.approx(1.0)
    assert precision_at_k([5, 4, 3, 2], [1, 2, 3, 4], 2) == 0.0
    assert precision_at_k([5, 4, 3, 2], [9, 1, 8, 0], 2) == 0.5


def test_paired_bootstrap_sign():
    df = pd.DataFrame({"topic": np.repeat(range(10), 2), "year": [1, 2] * 10, "target": 1.0})
    good = df.assign(pred=1.0)
    bad = df.assign(pred=0.0)
    r = paired_bootstrap_mae(good, bad, n_boot=200)
    assert r["mae_diff"] == pytest.approx(-1.0) and r["p_a_better"] == 1.0
