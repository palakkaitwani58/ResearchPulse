"""Leakage checks for the rolling-origin experiment and consistency of reported results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import modeling
from src import temporal_features as tf

ROOT = Path(__file__).resolve().parents[1]


def _table(n_topics=8, years=range(2013, 2026), seed=0):
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame(rng.poisson(40, size=(n_topics, len(years))), columns=list(years))
    totals = counts.sum(axis=0)
    feat = tf.topic_year_features(counts, totals)
    for c in tf.SEMANTIC_FEATURES:
        feat[c] = rng.normal(size=len(feat))
    return tf.add_target(feat, counts, totals, horizon=1)


def test_training_rows_only_use_observed_targets():
    table = _table()
    preds = modeling.rolling_origin_forecast(table, [2021, 2023], horizon=1,
                                             feature_sets={"t": tf.TEMPORAL_FEATURES})
    first = 2013 + 3 - 1
    for t, g in preds.groupby("year"):
        expected = table[(table["year"] >= first) & (table["year"] <= t - 1) & table["target"].notna()]
        assert g["n_train"].iloc[0] == len(expected)


def test_future_target_changes_do_not_change_predictions():
    """Perturbing data after the test origin must not change predictions for that origin."""
    table = _table()
    a = modeling.rolling_origin_forecast(table, [2021], feature_sets={"t": tf.TEMPORAL_FEATURES})
    t2 = table.copy()
    t2.loc[t2["year"] >= 2022, tf.TEMPORAL_FEATURES + ["target"]] = 123.0
    b = modeling.rolling_origin_forecast(t2, [2021], feature_sets={"t": tf.TEMPORAL_FEATURES})
    np.testing.assert_allclose(a["pred"].to_numpy(), b["pred"].to_numpy())


@pytest.mark.skipif(not (ROOT / "results/tables/model_results.csv").exists(), reason="pipeline not run")
def test_reported_numbers_match_saved_results():
    """Key numbers quoted in results/findings.md must match the saved tables."""
    text = (ROOT / "results/findings.md").read_text()
    comp = pd.read_csv(ROOT / "results/tables/cluster_method_comparison.csv").set_index("method")
    for m in ["embedding", "lsa", "tfidf"]:
        assert f"{comp.loc[m, 'nmi_vs_openalex']:.3f}" in text
    mr = pd.read_csv(ROOT / "results/tables/model_results.csv")
    m = mr[(mr.target == "share_h1")]
    rf = m[(m.model == "RandomForest") & (m.feature_set == "temporal+semantic")].iloc[0]
    nc = m[m.model == "no_change"].iloc[0]
    assert f"{rf['MAE']:.3f}" in text and f"{nc['MAE']:.3f}" in text
    assert f"{rf['Precision@K']:.2f}" in text
    noise = json.loads((ROOT / "results/tables/sampling_noise.json").read_text())
    assert f"{noise['noise_share_of_target_var']:.0%}".replace("%", " %") in text
