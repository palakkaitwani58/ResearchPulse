"""End-to-end ResearchPulse pipeline.

Usage::

    python run_pipeline.py                 # all stages (data must be collected first)
    python run_pipeline.py --stages topics temporal forecast

Stages: preprocess, eda, embed, topics, temporal, forecast, explain, errors, robustness, export.
Every stage reads the outputs of the previous ones from disk, so stages can be
re-run individually. Data collection is a separate step:
``python -m src.data_collection``.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.inspection import permutation_importance
from sklearn.metrics import adjusted_rand_score

import config
from src import clustering, embeddings, emergence_scoring, evaluation, modeling, preprocessing
from src import temporal_features as tf
from src import topic_analysis as ta
from src import visualization as viz

warnings.filterwarnings("ignore", category=FutureWarning)
T = config.TABLE_DIR
DASH = config.RESULTS_DIR / "dashboard"
YEARS = list(range(config.START_YEAR, config.END_YEAR + 1))


def _json(obj, name):
    T.mkdir(parents=True, exist_ok=True)
    (T / name).write_text(json.dumps(obj, indent=2, default=float))


def load_clean() -> pd.DataFrame:
    return pd.read_parquet(config.CLEAN_FILE)


def fit_mask(df) -> np.ndarray:
    return (df["year"] <= config.TOPIC_FIT_END_YEAR).to_numpy()


# --------------------------------------------------------------------------- stages
def stage_preprocess():
    preprocessing.main()


def stage_eda():
    df = load_clean()
    log = json.loads(config.COLLECTION_LOG.read_text())
    raw = preprocessing.load_raw()
    viz.papers_per_year(log)
    viz.abstract_lengths(df)
    viz.type_mix(df)
    per_year = df.groupby("year").agg(papers=("openalex_id", "size"),
                                      median_abstract_words=("abstract_words", "median"),
                                      median_citations=("cited_by_count", "median"))
    pop = pd.Series({int(y): v["population"] for y, v in log["per_year"].items()}, name="population")
    per_year = per_year.join(pop)
    per_year["sample_rate"] = per_year["papers"] / per_year["population"]
    per_year.to_csv(T / "eda_per_year.csv")
    missing = {
        "raw_records": len(raw),
        "missing_doi_pct": round(100 * raw["doi"].isna().mean(), 2),
        "missing_title_pct": round(100 * (raw["title_raw"].fillna("").str.strip() == "").mean(), 2),
        "missing_abstract_pct": round(100 * (raw["abstract_raw"] == "").mean(), 2),
        "missing_full_date_pct": round(100 * raw["publication_date"].isna().mean(), 2),
        "jan1_date_pct": round(100 * raw["publication_date"].fillna("").str.endswith("-01-01").mean(), 2),
        "missing_oa_topic_pct": round(100 * raw["oa_topic"].isna().mean(), 2),
    }
    _json(missing, "eda_missingness.json")
    top_oa = (pd.crosstab(df["oa_topic"], df["year"]))
    top_oa = top_oa.loc[top_oa.sum(axis=1).nlargest(15).index]
    top_oa.to_csv(T / "eda_top_openalex_topics.csv")
    print(per_year.to_string())
    print(missing)


def stage_embed():
    df = load_clean()
    t0 = time.time()
    emb = embeddings.load_or_compute_embeddings(df["text"].tolist(), df["openalex_id"].tolist())
    print(f"embeddings {emb.shape} in {time.time() - t0:.0f}s")


def _keywords_and_npmi(texts, labels, X_bin, vidx):
    kw = ta.ctfidf_keywords(texts, labels)
    words = [kw[k] for k in sorted(kw)]
    return kw, float(np.mean(clustering.npmi_coherence(words, X_bin, vidx))), \
        clustering.topic_diversity(words)


def stage_topics():
    df = load_clean()
    emb = np.load(config.EMBEDDINGS_FILE)
    mask = fit_mask(df)
    texts = df["text"].tolist()
    ref = df["oa_topic"].to_numpy(dtype=object)

    # binary doc-term matrix for NPMI (same tokenisation as keyword extraction)
    cv = CountVectorizer(stop_words=ta.STOP_WORDS, ngram_range=(1, 2), min_df=5, binary=True,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b")
    X_bin = cv.fit_transform(texts).tocsc()
    vidx = {w: i for i, w in enumerate(cv.get_feature_names_out())}

    # 1) choose k for the embedding model
    sweep = []
    for k in config.K_SWEEP:
        km, lab = clustering.fit_kmeans(emb, k, fit_mask=mask)
        _, npmi, div = _keywords_and_npmi(texts, lab, X_bin, vidx)
        row = {"k": k, "silhouette": clustering.embedding_silhouette(emb, lab), "npmi": npmi,
               "diversity": div, **clustering.reference_agreement(lab, ref),
               "min_cluster": int(np.bincount(lab).min())}
        sweep.append(row)
        print(row, flush=True)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(T / "k_sweep.csv", index=False)
    viz.k_sweep(sweep)

    # 2) compare representations at the chosen k (H1)
    k = config.N_TOPICS
    X_tfidf, _ = embeddings.tfidf_matrix(texts, fit_mask=mask)
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    X_lsa = normalize(TruncatedSVD(100, random_state=config.RANDOM_SEED)
                      .fit(X_tfidf[mask]).transform(X_tfidf))
    reps = {"embedding": emb, "lsa": X_lsa, "tfidf": X_tfidf}
    comp = []
    for name, X in reps.items():
        km, lab = clustering.fit_kmeans(X, k, fit_mask=mask)
        _, npmi, div = _keywords_and_npmi(texts, lab, X_bin, vidx)
        row = {"method": name, "k": k, "npmi": npmi, "diversity": div,
               **clustering.reference_agreement(lab, ref),
               "stability_ari": clustering.seed_stability(X, k, fit_mask=mask),
               "largest_cluster_pct": 100 * np.bincount(lab).max() / len(lab)}
        comp.append(row)
        print(row, flush=True)
    comp = pd.DataFrame(comp)
    comp.to_csv(T / "cluster_method_comparison.csv", index=False)
    viz.method_comparison(comp)

    # 3) final topic model
    km, labels = clustering.fit_kmeans(emb, k, fit_mask=mask)
    cents = km.cluster_centers_
    cents_n = cents / np.linalg.norm(cents, axis=1, keepdims=True)
    sim = np.einsum("ij,ij->i", emb, cents_n[labels])
    kw = ta.ctfidf_keywords(texts, labels)
    reps_p = ta.representative_papers(df, emb, labels, cents)
    dom = ta.dominant_reference_topics(df, labels)
    npmi_per = dict(zip(sorted(kw), clustering.npmi_coherence([kw[t] for t in sorted(kw)],
                                                              X_bin, vidx)))
    # per-topic stability: best Jaccard match in two re-fits with other seeds
    stab = {t: [] for t in range(k)}
    for s in (7, 13):
        _, lab2 = clustering.fit_kmeans(emb, k, seed=s, fit_mask=mask)
        ct = pd.crosstab(labels, lab2).to_numpy()
        size_a, size_b = ct.sum(1), ct.sum(0)
        jac = ct / (size_a[:, None] + size_b[None, :] - ct)
        for t in range(k):
            stab[t].append(float(jac[t].max()))
    cent_sim = cents_n @ cents_n.T
    np.fill_diagonal(cent_sim, -1)
    topics = []
    for t in range(k):
        nbrs = np.argsort(-cent_sim[t])[:5]
        topics.append({
            "topic": t, "label": ta.make_label(kw[t]), "keywords": kw[t],
            "n_papers": int((labels == t).sum()),
            "n_papers_fit_period": int(((labels == t) & mask).sum()),
            "representative_papers": reps_p[t], "dominant_openalex_topics": dom[t],
            "npmi": round(float(npmi_per[t]), 4),
            "stability_jaccard": round(float(np.mean(stab[t])), 3),
            "neighbors": [int(n) for n in nbrs],
            "neighbor_similarity": [round(float(cent_sim[t, n]), 3) for n in nbrs],
        })
    (DASH).mkdir(parents=True, exist_ok=True)
    (DASH / "topics.json").write_text(json.dumps(topics, indent=1))
    np.save(config.PROCESSED_DIR / "centroids.npy", cents_n)

    # 2-D map for visualisation only (t-SNE on a sample)
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = np.sort(rng.choice(len(df), size=min(6000, len(df)), replace=False))
    xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=40,
              random_state=config.RANDOM_SEED).fit_transform(emb[idx])
    xy_full = np.full((len(df), 2), np.nan)
    xy_full[idx] = xy
    assign = pd.DataFrame({"openalex_id": df["openalex_id"], "year": df["year"], "topic": labels,
                           "sim_to_centroid": sim, "x": xy_full[:, 0], "y": xy_full[:, 1]})
    assign.to_parquet(config.ASSIGNMENTS_FILE, index=False)
    _json({"k": k, "silhouette": clustering.embedding_silhouette(emb, labels),
           "mean_npmi": float(np.mean(list(npmi_per.values()))),
           "mean_stability_jaccard": float(np.mean([np.mean(v) for v in stab.values()]))},
          "final_topic_model.json")
    print("topics done")


def build_table(df, emb, assign, topics):
    """Topic-year table with temporal + semantic features (all backward-looking)."""
    k = len(topics)
    counts = tf.count_matrix(assign["topic"], assign["year"], range(k), YEARS)
    totals = assign.groupby("year").size().reindex(YEARS)
    feat = tf.topic_year_features(counts, totals)

    # semantic features per topic-year
    labels = assign["topic"].to_numpy()
    years = assign["year"].to_numpy()
    oa = df["oa_topic"].fillna("NA").to_numpy()
    rows = []
    for t in range(k):
        cum = np.zeros(emb.shape[1])
        for y in YEARS:
            m = (labels == t) & (years == y)
            n = int(m.sum())
            row = {"topic": t, "year": y, "novelty": np.nan, "cohesion": np.nan, "oa_diversity": np.nan}
            if n >= 3:
                mean = emb[m].mean(axis=0)
                row["cohesion"] = float(np.linalg.norm(mean))
                if np.linalg.norm(cum) > 0:
                    row["novelty"] = float(1 - (mean @ cum) / (np.linalg.norm(mean) * np.linalg.norm(cum)))
                p = pd.Series(oa[m]).value_counts(normalize=True).to_numpy()
                row["oa_diversity"] = float(-(p * np.log(p)).sum() / np.log(n)) if n > 1 else 0.0
            if n:
                cum = cum + emb[m].sum(axis=0)
            rows.append(row)
    sem = pd.DataFrame(rows)
    feat = feat.merge(sem, on=["topic", "year"], how="left")
    nbrs = {t["topic"]: t["neighbors"] for t in topics}
    feat = tf.neighbor_feature(feat, nbrs)
    return feat, counts, totals


def stage_temporal():
    df = load_clean()
    emb = np.load(config.EMBEDDINGS_FILE)
    assign = pd.read_parquet(config.ASSIGNMENTS_FILE)
    topics = json.loads((DASH / "topics.json").read_text())
    feat, counts, totals = build_table(df, emb, assign, topics)
    feat.to_parquet(config.PROCESSED_DIR / "topic_year_features.parquet", index=False)
    counts.to_csv(DASH / "topic_counts.csv")
    totals.rename("papers").to_csv(DASH / "year_totals.csv")

    em = emergence_scoring.emergence_score(counts, totals, config.END_YEAR)
    labels = {t["topic"]: t["label"] for t in topics}
    em.insert(0, "label", em.index.map(labels))
    em.to_csv(DASH / "emergence_scores.csv")
    print(em.head(10)[["label", "emergence_score", "recent_growth", "share_change"]].to_string())
    viz.top_topic_trends(counts, totals, labels, em.index[:6].tolist(), "trends_top_emerging",
                         f"Top-6 topics by Emergence Score ({config.END_YEAR})")
    viz.top_topic_trends(counts, totals, labels, em.index[-6:].tolist(), "trends_bottom",
                         f"Bottom-6 topics by Emergence Score ({config.END_YEAR})")

    # trajectory classes (H2): shape of share over the whole period
    share = counts.div(totals, axis=1)
    x = np.arange(len(YEARS))
    traj = []
    for t in counts.index:
        s = np.log(share.loc[t] + 1e-4)
        slope_all = np.polyfit(x, s, 1)[0]
        slope_early = np.polyfit(x[:6], s[:6], 1)[0]
        slope_late = np.polyfit(x[-5:], s[-5:], 1)[0]
        if slope_late > 0.05 and slope_early > 0.05:
            cls = "sustained growth"
        elif slope_late > 0.05:
            cls = "recent growth"
        elif slope_late < -0.05 and slope_early > 0.05:
            cls = "rise then decline"
        elif slope_late < -0.05:
            cls = "declining"
        else:
            cls = "stable"
        traj.append({"topic": t, "label": labels[t], "slope_all": slope_all,
                     "slope_2013_2018": slope_early, "slope_2021_2025": slope_late,
                     "trajectory": cls, "peak_year": int(share.loc[t].idxmax())})
    traj = pd.DataFrame(traj)
    traj.to_csv(DASH / "trajectories.csv", index=False)
    print(traj["trajectory"].value_counts().to_string())


def _forecast_table(kind="share", horizon=config.HORIZON):
    feat = pd.read_parquet(config.PROCESSED_DIR / "topic_year_features.parquet")
    counts = pd.read_csv(DASH / "topic_counts.csv", index_col=0)
    counts.columns = counts.columns.astype(int)
    totals = pd.read_csv(DASH / "year_totals.csv", index_col=0)["papers"]
    return tf.add_target(feat, counts, totals, horizon=horizon, kind=kind), counts, totals


def _emergence_backtest(table, counts, totals, origins):
    rows = []
    for t in origins:
        em = emergence_scoring.emergence_score(counts, totals, t)
        sub = table[(table["year"] == t) & table["target"].notna()].set_index("topic")
        sub = sub.join(em[["emergence_score", "recent_growth", "share_change", "consistency",
                           "recent_volume"]])
        rows.append(sub.reset_index())
    return pd.concat(rows)


def stage_forecast():
    results = {}
    all_summ = []
    for kind, horizon in [("share", 1), ("share", 2), ("count", 1)]:
        table, counts, totals = _forecast_table(kind, horizon)
        origins = [t for t in config.TEST_ORIGINS if t + horizon <= config.END_YEAR]
        preds = modeling.rolling_origin_forecast(table, origins, horizon=horizon, kind=kind)
        summ = evaluation.summarize(preds)
        bt = _emergence_backtest(table, counts, totals, origins)
        extra = [evaluation.ranking_scores(bt, "emergence_score", "EmergenceScore")]
        for comp in ["recent_growth", "share_change", "consistency", "recent_volume"]:
            extra.append(evaluation.ranking_scores(bt, comp, f"ES component: {comp}"))
        bt["log_count_rank"] = bt["log_count"]
        extra.append(evaluation.ranking_scores(bt, "log_count_rank", "count_rank"))
        summ = pd.concat([summ, pd.DataFrame(extra)], ignore_index=True)
        sizes = preds[preds["model"] == "no_change"].groupby("year").size().tolist()
        summ["P@K_pvalue_vs_random"] = [evaluation.random_ranking_pvalue(v, sizes) if v == v else np.nan
                                        for v in summ["Precision@K"]]
        summ.insert(0, "target", f"{kind}_h{horizon}")
        all_summ.append(summ)
        tag = f"{kind}_h{horizon}"
        preds.to_parquet(T / f"predictions_{tag}.parquet", index=False)
        # paired bootstrap: every ML model vs the best baseline (by MAE)
        base = summ[summ["feature_set"] == "baseline"].sort_values("MAE").iloc[0]["model"]
        b = preds[(preds["model"] == base)]
        boots = []
        for (m, fs), g in preds[~preds["feature_set"].eq("baseline")].groupby(["model", "feature_set"]):
            boots.append({"model": m, "feature_set": fs, "vs": base,
                          **evaluation.paired_bootstrap_mae(g, b)})
        # semantic vs temporal-only for the same model (H4)
        for m in modeling.get_models():
            a = preds[(preds["model"] == m) & (preds["feature_set"] == "temporal+semantic")]
            c = preds[(preds["model"] == m) & (preds["feature_set"] == "temporal")]
            boots.append({"model": m, "feature_set": "temporal+semantic", "vs": f"{m} (temporal)",
                          **evaluation.paired_bootstrap_mae(a, c)})
        results[tag] = boots
        print(f"\n=== target {tag} (origins {origins}) ===")
        print(summ.drop(columns="target").round(4).to_string(index=False))
        print(pd.DataFrame(boots).round(4).to_string(index=False))
    pd.concat(all_summ).to_csv(T / "model_results.csv", index=False)
    _json(results, "bootstrap_tests.json")
    main = pd.concat(all_summ)
    main = main[main["target"] == "share_h1"]
    viz.model_comparison(main[~main["model"].str.startswith("ES component")])


def stage_explain():
    table, _, _ = _forecast_table("share", 1)
    cols = modeling.FEATURE_SETS["temporal+semantic"]
    imps = []
    data = table[(table["year"] >= config.START_YEAR + config.MIN_HISTORY - 1) & table["target"].notna()]
    for m_name in ["RandomForest", "HistGradientBoosting", "Ridge"]:
        for t in config.TEST_ORIGINS:
            train = data[data["year"] <= t - 1]
            test = data[data["year"] == t]
            if test.empty:
                continue
            model = modeling.get_models()[m_name].fit(train[cols], train["target"])
            r = permutation_importance(model, test[cols], test["target"], n_repeats=30,
                                       random_state=config.RANDOM_SEED,
                                       scoring="neg_mean_absolute_error")
            for f, v in zip(cols, r.importances_mean):
                imps.append({"model": m_name, "year": t, "feature": f, "importance": v})
    imps = pd.DataFrame(imps)
    agg = (imps.groupby(["model", "feature"])["importance"]
           .agg(importance_mean="mean", importance_std="std").reset_index())
    # stability: rank correlation of importances across test years
    from scipy.stats import spearmanr
    stab = {}
    for m, g in imps.groupby("model"):
        piv = g.pivot(index="feature", columns="year", values="importance")
        rs = [spearmanr(piv[a], piv[b]).statistic for i, a in enumerate(piv.columns)
              for b in piv.columns[i + 1:]]
        stab[m] = float(np.nanmean(rs))
    agg.to_csv(T / "feature_importance.csv", index=False)
    imps.to_csv(T / "feature_importance_by_year.csv", index=False)
    viz.feature_importance(agg[agg["model"] == "RandomForest"], "feature_importance_rf")
    # standardised ridge coefficients (fit on all rows up to last origin)
    model, _ = modeling.fit_final(table, "Ridge", cols, config.END_YEAR - 1)
    coefs = pd.DataFrame({"feature": cols, "std_coef": model[-1].coef_,
                          "alpha": model[-1].alpha_})
    coefs.to_csv(T / "ridge_coefficients.csv", index=False)
    _json({"importance_rank_stability_spearman": stab}, "importance_stability.json")
    print(agg.sort_values(["model", "importance_mean"], ascending=[True, False]).round(4).to_string())
    print(coefs.round(4).to_string(), stab)


def stage_errors():
    df = load_clean()
    assign = pd.read_parquet(config.ASSIGNMENTS_FILE)
    topics = {t["topic"]: t for t in json.loads((DASH / "topics.json").read_text())}
    table, counts, totals = _forecast_table("share", 1)
    preds = pd.read_parquet(T / "predictions_share_h1.parquet")
    summ = pd.read_csv(T / "model_results.csv")
    summ = summ[(summ["target"] == "share_h1") & ~summ["feature_set"].isin(["baseline", "ranking-only"])]
    best = summ.sort_values("Precision@K", ascending=False).iloc[0]
    p = preds[(preds["model"] == best["model"]) & (preds["feature_set"] == best["feature_set"])]
    p = p.merge(table[["topic", "year", "count", "volatility3", "topic_age", "log_count"]],
                on=["topic", "year"])
    rows = []
    for y, g in p.groupby("year"):
        k = evaluation.k_for(len(g))
        top_true = set(g.nlargest(k, "target")["topic"])
        top_pred = set(g.nlargest(k, "pred")["topic"])
        for _, r in g.iterrows():
            status = ("TP" if r.topic in top_true and r.topic in top_pred else
                      "FP" if r.topic in top_pred else "FN" if r.topic in top_true else "TN")
            rows.append({**r.to_dict(), "status": status, "label": topics[int(r.topic)]["label"]})
    err = pd.DataFrame(rows)
    err["abs_error"] = (err["target"] - err["pred"]).abs()
    err.to_csv(T / "error_analysis_rows.csv", index=False)

    base = preds[preds["model"] == "no_change"][["topic", "year", "pred"]].rename(columns={"pred": "base"})
    e2 = err.merge(base, on=["topic", "year"])
    e2["base_error"] = (e2["target"] - e2["base"]).abs()
    e2["size_bin"] = pd.qcut(e2["count"], 4, labels=["Q1 small", "Q2", "Q3", "Q4 large"])
    e2["vol_bin"] = pd.qcut(e2["volatility3"], 4, labels=["Q1 stable", "Q2", "Q3", "Q4 volatile"])
    by_size = e2.groupby("size_bin", observed=True)[["abs_error", "base_error"]].mean()
    by_size["median_count"] = e2.groupby("size_bin", observed=True)["count"].median()
    by_vol = e2.groupby("vol_bin", observed=True)[["abs_error", "base_error"]].mean()
    # emerging events missed: is the realised growth large relative to sampling noise?
    by_size.to_csv(T / "error_by_topic_size.csv")
    by_vol.to_csv(T / "error_by_volatility.csv")

    # drift of later papers away from the frozen (<=2021) topic model
    drift = assign.groupby("year")["sim_to_centroid"].agg(mean_sim="mean").reset_index()
    far = np.quantile(assign.loc[assign["year"] <= config.TOPIC_FIT_END_YEAR, "sim_to_centroid"], 0.05)
    drift["pct_far_from_any_topic"] = assign.groupby("year")["sim_to_centroid"].apply(
        lambda s: 100 * (s < far).mean()).values
    drift.to_csv(T / "topic_fit_drift.csv", index=False)
    viz.ood_distance(drift)

    # terminology change: share of papers mentioning a term, by year
    terms = {"neural network": r"\bneural networks?\b", "deep learning": r"\bdeep learning\b",
             "transformer": r"\btransformers?\b", "large language model": r"\blarge language models?\b|\bllms?\b",
             "chatgpt / gpt": r"\bchatgpt\b|\bgpt-?\d", "fuzzy": r"\bfuzzy\b",
             "explainable / XAI": r"\bexplainab\w*\b|\bxai\b", "diffusion model": r"\bdiffusion models?\b"}
    low = df["text"].str.lower()
    term_rows = {name: low.str.contains(rx, regex=True).groupby(df["year"]).mean() * 100
                 for name, rx in terms.items()}
    pd.DataFrame(term_rows).to_csv(T / "terminology_by_year.csv")

    # citations are not comparable across years (older papers had longer to accumulate)
    cit = df.groupby("year")["cited_by_count"].agg(["median", "mean"])
    cit.to_csv(T / "citations_by_year.csv")

    # how much of the target is sampling noise? (counts come from a 5% sample)
    nxt = counts.shift(-1, axis=1).stack().rename("count_next").reset_index()
    nxt.columns = ["topic", "year", "count_next"]
    e3 = err.merge(nxt, on=["topic", "year"])
    noise = evaluation.sampling_noise_share(e3["count"], e3["count_next"])
    noise["target_var"] = float(e3["target"].var())
    noise["noise_share_of_target_var"] = noise["noise_var"] / noise["target_var"]
    noise["model_mae"] = float(e3["abs_error"].mean())
    noise["median_topic_year_count_test"] = float(e3["count"].median())
    _json(noise, "sampling_noise.json")
    print("sampling noise:", noise)
    _json({"best_model": best["model"], "best_feature_set": best["feature_set"],
           "status_counts": err["status"].value_counts().to_dict(),
           "far_threshold_sim": float(far)}, "error_analysis_summary.json")
    print(err.groupby("status")[["count", "volatility3", "abs_error"]].mean().round(3))
    print(by_size.round(3), by_vol.round(3), drift.round(3), sep="\n")
    print(pd.DataFrame(term_rows).round(2).to_string())


def stage_export():
    """Light-weight files used by the dashboard (committed to git)."""
    df = load_clean()
    assign = pd.read_parquet(config.ASSIGNMENTS_FILE)
    light = df[["openalex_id", "title", "year", "cited_by_count", "oa_topic", "type"]].merge(
        assign[["openalex_id", "topic", "sim_to_centroid", "x", "y"]], on="openalex_id")
    light.to_parquet(DASH / "papers_light.parquet", index=False)
    feat = pd.read_parquet(config.PROCESSED_DIR / "topic_year_features.parquet")
    feat.to_csv(DASH / "topic_year_features.csv", index=False)
    log = json.loads(config.COLLECTION_LOG.read_text())
    clog = json.loads((T / "cleaning_log.json").read_text())
    summ = {
        "collection": log, "cleaning": clog,
        "final_topic_model": json.loads((T / "final_topic_model.json").read_text()),
        "n_papers": int(len(df)), "years": [config.START_YEAR, config.END_YEAR],
        "topic_fit_end_year": config.TOPIC_FIT_END_YEAR, "test_origins": config.TEST_ORIGINS,
        "embedding_model": config.EMBEDDING_MODEL, "emergence_weights": config.EMERGENCE_WEIGHTS,
        "recent_window": config.RECENT_WINDOW,
    }
    (DASH / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(f"exported dashboard data: {len(light):,} papers")


def _neighbors_from_centroids(cents_n, n=5):
    sim = cents_n @ cents_n.T
    np.fill_diagonal(sim, -1)
    return [{"topic": t, "neighbors": [int(j) for j in np.argsort(-sim[t])[:n]]} for t in range(len(sim))]


def _run_h1(table, kind="share"):
    origins = [t for t in config.TEST_ORIGINS if t + 1 <= config.END_YEAR]
    preds = modeling.rolling_origin_forecast(table, origins, horizon=1, kind=kind)
    summ = evaluation.summarize(preds)
    sizes = preds[preds["model"] == "no_change"].groupby("year").size().tolist()
    summ["P@K_pvalue_vs_random"] = [evaluation.random_ranking_pvalue(v, sizes) if v == v else np.nan
                                    for v in summ["Precision@K"]]
    return preds, summ


def stage_robustness():
    """(a) split-half control for sampling noise, (b) sensitivity to k, (c) LLM case study."""
    df = load_clean()
    emb = np.load(config.EMBEDDINGS_FILE)
    assign = pd.read_parquet(config.ASSIGNMENTS_FILE)
    topics = json.loads((DASH / "topics.json").read_text())
    out = []

    # (a) features from one random half of the papers, target from the other half
    rng = np.random.default_rng(config.RANDOM_SEED)
    half = rng.integers(0, 2, len(df))
    for a, b in [(0, 1), (1, 0)]:
        ma, mb = half == a, half == b
        feat_a, _, _ = build_table(df[ma].reset_index(drop=True), emb[ma],
                                   assign[ma].reset_index(drop=True), topics)
        counts_b = tf.count_matrix(assign.loc[mb, "topic"], assign.loc[mb, "year"], range(len(topics)), YEARS)
        totals_b = assign[mb].groupby("year").size().reindex(YEARS)
        table = tf.add_target(feat_a, counts_b, totals_b, horizon=1, kind="share")
        _, summ = _run_h1(table)
        summ.insert(0, "experiment", f"split-half (features half {a} -> target half {b})")
        out.append(summ)

    # (b) sensitivity to the number of topics
    mask = fit_mask(df)
    for k in [40, 80]:
        km, lab = clustering.fit_kmeans(emb, k, fit_mask=mask)
        cents_n = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        a2 = assign.assign(topic=lab)
        feat, counts, totals = build_table(df, emb, a2, _neighbors_from_centroids(cents_n))
        table = tf.add_target(feat, counts, totals, horizon=1, kind="share")
        _, summ = _run_h1(table)
        summ.insert(0, "experiment", f"k={k}")
        out.append(summ)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(T / "robustness_results.csv", index=False)
    print(res.round(4).to_string(index=False))

    # (c) where did LLM papers go under the frozen 2021 topic model?
    labels = {t["topic"]: t["label"] for t in topics}
    llm = df["text"].str.lower().str.contains(r"\blarge language models?\b|\bllms?\b", regex=True)
    sub = assign[llm & (df["year"] >= 2023)]
    dist = sub["topic"].value_counts(normalize=True).head(10).rename("share_of_llm_papers").reset_index()
    dist["label"] = dist["topic"].map(labels)
    dist["mean_sim_to_centroid_llm"] = dist["topic"].map(sub.groupby("topic")["sim_to_centroid"].mean())
    dist["mean_sim_to_centroid_all_2023_25"] = dist["topic"].map(
        assign[assign["year"] >= 2023].groupby("topic")["sim_to_centroid"].mean())
    dist.to_csv(T / "case_study_llm_topics.csv", index=False)
    print(f"LLM-mentioning papers 2023-2025: {len(sub)}")
    print(dist.round(3).to_string(index=False))
    preds = pd.read_parquet(T / "predictions_share_h1.parquet")
    top_llm = dist["topic"].head(3).tolist()
    rank = preds[(preds["model"] == "RandomForest") & (preds["feature_set"] == "temporal+semantic")].copy()
    rank["rf_pred_rank"] = rank.groupby("year")["pred"].rank(ascending=False)
    rank["true_rank"] = rank.groupby("year")["target"].rank(ascending=False)
    cs = rank[rank["topic"].isin(top_llm)][["year", "topic", "pred", "target", "rf_pred_rank", "true_rank"]]
    cs = cs.assign(label=cs["topic"].map(labels)).rename(columns={"pred": "rf_pred"})
    cs.to_csv(T / "case_study_llm_predictions.csv", index=False)
    print(cs.round(3).to_string(index=False))


STAGES = {"preprocess": stage_preprocess, "eda": stage_eda, "embed": stage_embed,
          "topics": stage_topics, "temporal": stage_temporal, "forecast": stage_forecast,
          "explain": stage_explain, "errors": stage_errors, "robustness": stage_robustness, "export": stage_export}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    args = ap.parse_args()
    for s in args.stages:
        t0 = time.time()
        print(f"\n##### stage: {s}", flush=True)
        STAGES[s]()
        print(f"##### {s} finished in {time.time() - t0:.0f}s", flush=True)
