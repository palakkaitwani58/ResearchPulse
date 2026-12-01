import numpy as np
import pandas as pd
import pytest

from src import temporal_features as tf

YEARS = list(range(2013, 2021))


def _data(seed=0):
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame(rng.integers(0, 50, size=(5, len(YEARS))), index=range(5), columns=YEARS)
    totals = counts.sum(axis=0) + 100
    return counts, totals


def test_count_matrix_fills_missing_cells():
    topics = pd.Series([0, 0, 1])
    years = pd.Series([2013, 2014, 2014])
    m = tf.count_matrix(topics, years, range(3), [2013, 2014, 2015])
    assert m.shape == (3, 3)
    assert m.loc[0, 2013] == 1 and m.loc[1, 2014] == 1 and m.loc[2].sum() == 0


def test_growth_values():
    counts = pd.DataFrame([[10, 20, 40]], columns=[2013, 2014, 2015])
    totals = pd.Series([100, 100, 100], index=[2013, 2014, 2015])
    f = tf.topic_year_features(counts, totals).set_index("year")
    assert np.isnan(f.loc[2013, "growth_1"])
    assert f.loc[2014, "growth_1"] == pytest.approx(np.log(20.5 / 10.5))
    assert f.loc[2015, "growth_2"] == pytest.approx(np.log(40.5 / 10.5))
    assert f.loc[2015, "share"] == pytest.approx(0.4)


def test_features_do_not_use_future_data():
    """Changing years > t must not change any feature at year t (no leakage)."""
    counts, totals = _data()
    base = tf.topic_year_features(counts, totals)
    cutoff = 2016
    c2, t2 = counts.copy(), totals.copy()
    c2.loc[:, c2.columns > cutoff] = 999
    t2[t2.index > cutoff] = 99999
    alt = tf.topic_year_features(c2, t2)
    cols = [c for c in base.columns if c not in ("topic", "year")]
    a = base[base["year"] <= cutoff][cols].to_numpy()
    b = alt[alt["year"] <= cutoff][cols].to_numpy()
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_target_is_future_share_growth():
    counts = pd.DataFrame([[10, 20, 20]], columns=[2013, 2014, 2015])
    totals = pd.Series([100, 100, 200], index=[2013, 2014, 2015])
    f = tf.add_target(tf.topic_year_features(counts, totals), counts, totals, horizon=1)
    f = f.set_index("year")
    exp = np.log(20 / 200 + 0.5 / 200) - np.log(20 / 100 + 0.5 / 100)
    assert f.loc[2014, "target"] == pytest.approx(exp)
    assert np.isnan(f.loc[2015, "target"])


def test_topic_age():
    counts = pd.DataFrame([[0, 6, 1, 8]], columns=[2013, 2014, 2015, 2016])
    totals = pd.Series([100] * 4, index=counts.columns)
    f = tf.topic_year_features(counts, totals, age_threshold=5).set_index("year")
    assert list(f["topic_age"]) == [-1, 0, 1, 2]


def test_neighbor_feature_mean():
    feat = pd.DataFrame({"topic": [0, 1, 2], "year": [2015] * 3, "share_growth_1": [0.1, 0.3, 0.5]})
    out = tf.neighbor_feature(feat, {0: [1, 2], 1: [0], 2: [0, 1]})
    assert out.set_index("topic").loc[0, "neighbor_share_growth"] == pytest.approx(0.4)
