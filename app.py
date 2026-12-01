"""ResearchPulse - interactive research dashboard (Streamlit).

Run locally:  streamlit run app.py
All numbers shown are read from files produced by `run_pipeline.py`
(results/dashboard and results/tables); nothing is hard-coded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DASH = ROOT / "results" / "dashboard"
TAB = ROOT / "results" / "tables"
# Validated categorical palette (fixed order, never cycled); grey for baselines.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BASE_GREY = "#9aa0a6"
ACCENT = PALETTE[0]

st.set_page_config(page_title="ResearchPulse", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1250px;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  .rp-note {color: #5f6368; font-size: 0.88rem;}
  .rp-card {border: 1px solid rgba(128,128,128,.25); border-radius: 8px; padding: .8rem 1rem;
            margin-bottom: .6rem;}
  h1, h2, h3 {letter-spacing: -0.01em;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading pipeline results…")
def load():
    req = ["summary.json", "topics.json", "topic_counts.csv", "year_totals.csv",
           "emergence_scores.csv", "trajectories.csv", "papers_light.parquet",
           "topic_year_features.csv"]
    missing = [f for f in req if not (DASH / f).exists()]
    if missing:
        return None, missing
    d = {
        "summary": json.loads((DASH / "summary.json").read_text()),
        "topics": {t["topic"]: t for t in json.loads((DASH / "topics.json").read_text())},
        "counts": pd.read_csv(DASH / "topic_counts.csv", index_col=0),
        "totals": pd.read_csv(DASH / "year_totals.csv", index_col=0)["papers"],
        "emergence": pd.read_csv(DASH / "emergence_scores.csv", index_col=0),
        "traj": pd.read_csv(DASH / "trajectories.csv"),
        "papers": pd.read_parquet(DASH / "papers_light.parquet"),
        "features": pd.read_csv(DASH / "topic_year_features.csv"),
    }
    d["counts"].columns = d["counts"].columns.astype(int)
    d["share"] = d["counts"].div(d["totals"], axis=1) * 100
    for name in ["model_results.csv", "feature_importance.csv", "ridge_coefficients.csv",
                 "error_analysis_rows.csv", "error_by_topic_size.csv", "error_by_volatility.csv",
                 "topic_fit_drift.csv", "terminology_by_year.csv", "citations_by_year.csv",
                 "cluster_method_comparison.csv", "k_sweep.csv", "eda_per_year.csv",
                 "feature_importance_by_year.csv"]:
        p = TAB / name
        d[name.removesuffix(".csv")] = pd.read_csv(p) if p.exists() else None
    for name in ["bootstrap_tests.json", "eda_missingness.json", "importance_stability.json",
                 "error_analysis_summary.json"]:
        p = TAB / name
        d[name.removesuffix(".json")] = json.loads(p.read_text()) if p.exists() else None
    p = TAB / "predictions_share_h1.parquet"
    d["preds"] = pd.read_parquet(p) if p.exists() else None
    f = ROOT / "results" / "findings.md"
    d["findings"] = f.read_text() if f.exists() else None
    return d, []


D, MISSING = load()
if D is None:
    st.error("Pipeline outputs are missing: " + ", ".join(MISSING) +
             ". Run `python -m src.data_collection` and `python run_pipeline.py` first.")
    st.stop()

TOPICS = D["topics"]
LABEL = {t: f"T{t} · {v['label']}" for t, v in TOPICS.items()}
YEARS = list(D["counts"].columns)
S = D["summary"]


def style(fig, height=380, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=48, b=10),
                      font=dict(size=12), hoverlabel=dict(font_size=12), showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, title=None))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)")
    return fig


def share_lines(topic_ids, title):
    sh = D["share"].loc[topic_ids].T
    sh.columns = [LABEL[t] for t in topic_ids]
    long = sh.reset_index(names="year").melt("year", var_name="topic", value_name="share")
    fig = px.line(long, x="year", y="share", color="topic", markers=True,
                  color_discrete_sequence=PALETTE, title=title,
                  labels={"share": "% of sampled AI papers", "year": "Year"})
    fig.update_traces(line_width=2, marker_size=7,
                      hovertemplate="%{fullData.name}<br>%{x}: %{y:.2f}%<extra></extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, 420)


def model_name(r):
    return r["model"] if r["feature_set"] in ("baseline", "ranking-only") else f"{r['model']} ({r['feature_set']})"


# --------------------------------------------------------------------------- sidebar
PAGES = ["Overview", "Research Trends", "Topic Explorer", "Model Comparison",
         "Research Insights", "Methodology"]
with st.sidebar:
    st.markdown("## 📈 ResearchPulse")
    st.caption("Early detection of emerging research trends in AI with NLP + temporal ML")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Data: OpenAlex, accessed {S['collection']['access_date_utc'][:10]} · "
               f"{S['n_papers']:,} papers · {S['years'][0]}–{S['years'][1]}")
    st.caption("All figures are computed by the pipeline in this repository.")


# --------------------------------------------------------------------------- pages
def page_overview():
    st.title("ResearchPulse")
    st.markdown("#### Machine-learning-based early detection of emerging research trends")
    st.markdown(
        "> **Research question.** Can semantic information from scientific papers, combined with "
        "temporal publication patterns, identify emerging research topics earlier than "
        "publication-count-based approaches?")
    pop = sum(v["population"] for v in S["collection"]["per_year"].values())
    c = st.columns(5)
    c[0].metric("Papers analysed", f"{S['n_papers']:,}")
    c[1].metric("Population sampled", f"{pop:,}", help="OpenAlex works matching the filters")
    c[2].metric("Years", f"{S['years'][0]}–{S['years'][1]}")
    c[3].metric("Topics discovered", S["final_topic_model"]["k"])
    mr = D["model_results"]
    if mr is not None:
        m = mr[mr["target"] == "share_h1"]
        best = m[~m["feature_set"].isin(["baseline", "ranking-only"])].sort_values("Precision@K").iloc[-1]
        c[4].metric("Best ML Precision@K", f"{best['Precision@K']:.2f}",
                    help=f"{model_name(best)}; random ranking = 0.25. Falls to ~0.3 in the noise-controlled "
                         "split-half experiment - see Model Comparison → Robustness.")

    left, right = st.columns([1.15, 1])
    with left:
        tot = D["totals"]
        per = pd.DataFrame({"year": [int(y) for y in S["collection"]["per_year"]],
                            "population": [v["population"] for v in S["collection"]["per_year"].values()]})
        fig = px.bar(per, x="year", y="population", title="AI-subfield works per year in OpenAlex (population)",
                     color_discrete_sequence=[ACCENT], labels={"population": "Works", "year": "Year"})
        fig.update_traces(hovertemplate="%{x}: %{y:,} works<extra></extra>", marker_cornerradius=4)
        st.plotly_chart(style(fig, 330, legend=False), use_container_width=True)
        st.caption(f"A {S['collection']['sample_fraction']:.0%} seeded random sample is drawn from every "
                   "year, so topic *shares* within the sample are unbiased estimates.")
    with right:
        em = D["emergence"].head(8)
        fig = px.bar(em.iloc[::-1], x="emergence_score", y=[LABEL[t] for t in em.index[::-1]],
                     orientation="h", title=f"Top topics by Emergence Score ({S['years'][1]})",
                     color_discrete_sequence=[ACCENT], labels={"emergence_score": "Score (0–100)", "y": ""})
        fig.update_traces(hovertemplate="%{y}<br>score %{x:.1f}<extra></extra>", marker_cornerradius=4)
        st.plotly_chart(style(fig, 330, legend=False), use_container_width=True)
    if D["findings"]:
        st.subheader("Key findings")
        st.markdown(D["findings"])


def page_trends():
    st.title("Research Trends")
    st.markdown("Topics ranked by the transparent **Emergence Score** (see Methodology). "
                f"Recent window: last {S['recent_window']} years up to {S['years'][1]}.")
    em = D["emergence"].copy()
    em = em.join(D["traj"].set_index("topic")[["trajectory", "peak_year"]])
    em["papers"] = [TOPICS[t]["n_papers"] for t in em.index]
    c1, c2, c3 = st.columns([2, 1.3, 1])
    q = c1.text_input("Search topics (keywords or label)", "")
    trajs = c2.multiselect("Trajectory", sorted(em["trajectory"].unique()))
    min_n = c3.number_input("Min. papers", 0, int(em["papers"].max()), 100, step=50)
    mask = em["papers"] >= min_n
    if q:
        ql = q.lower()
        mask &= [ql in em.at[t, "label"].lower() or any(ql in k for k in TOPICS[t]["keywords"])
                 for t in em.index]
    if trajs:
        mask &= em["trajectory"].isin(trajs)
    view = em[mask]
    if view.empty:
        st.warning("No topics match these filters.")
        return
    show = view[["label", "emergence_score", "rank", "recent_growth", "share_change", "consistency",
                 "papers", "trajectory", "peak_year"]].copy()
    show.insert(0, "topic", [f"T{t}" for t in show.index])
    st.dataframe(show, hide_index=True, use_container_width=True, height=320, column_config={
        "emergence_score": st.column_config.ProgressColumn("Emergence score", min_value=0, max_value=100, format="%.1f"),
        "recent_growth": st.column_config.NumberColumn("Recent share growth /yr", format="%.3f",
                                                       help="(ln share_T − ln share_T−W)/W"),
        "share_change": st.column_config.NumberColumn("ln(recent/historical share)", format="%.3f"),
        "consistency": st.column_config.NumberColumn("Consistency", format="%.2f"),
    })
    default = view.index[:min(5, len(view))].tolist()
    picks = st.multiselect("Compare topics (max 8)", view.index.tolist(), default=default,
                           format_func=lambda t: LABEL[t], max_selections=8)
    if picks:
        st.plotly_chart(share_lines(picks, "Share of AI papers over time"), use_container_width=True)
        st.caption("Shares (not raw counts) are shown because the whole field grew ~5× from 2013 to 2025.")
    tc = D["traj"]["trajectory"].value_counts().reset_index()
    fig = px.bar(tc, x="trajectory", y="count", title="Trajectory classes across all topics (H2)",
                 color_discrete_sequence=[ACCENT], labels={"count": "Topics", "trajectory": ""})
    fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y} topics<extra></extra>")
    st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
    st.caption("Classes are rule-based on the slope of log-share in 2013–2018 vs 2021–2025 "
               "(threshold ±0.05/yr); see Methodology.")


def page_explorer():
    st.title("Topic Explorer")
    order = D["emergence"].index.tolist()
    t = st.selectbox("Select a topic (ordered by Emergence Score)", order, format_func=lambda t: LABEL[t])
    info = TOPICS[t]
    em = D["emergence"].loc[t]
    tr = D["traj"].set_index("topic").loc[t]
    st.markdown(f"### T{t} · {info['label']}")
    st.markdown("<span class='rp-note'>Label generated automatically from the top-3 c-TF-IDF keywords "
                "(no manual relabelling).</span>", unsafe_allow_html=True)
    c = st.columns(5)
    c[0].metric("Papers", f"{info['n_papers']:,}")
    c[1].metric("Emergence score", f"{em['emergence_score']:.1f}", help=f"rank {int(em['rank'])}/{len(order)}")
    c[2].metric("Recent share growth/yr", f"{em['recent_growth']:+.3f}")
    c[3].markdown(f"<div style='font-size:.85rem'>Trajectory</div><div style='font-size:1.25rem;"
                  f"padding-top:.35rem'>{tr['trajectory']}</div>", unsafe_allow_html=True)
    c[4].metric("Seed stability", f"{info['stability_jaccard']:.2f}",
                help="Mean best-match Jaccard overlap with K-Means re-fits using other seeds (1 = identical)")
    l, r = st.columns([1.3, 1])
    with l:
        cnt = D["counts"].loc[t]
        fig = go.Figure()
        fig.add_bar(x=YEARS, y=cnt.values, name="Papers in sample", marker_color=ACCENT,
                    marker_cornerradius=4, hovertemplate="%{x}: %{y} papers<extra></extra>")
        fig.add_vline(x=S["topic_fit_end_year"] + 0.5, line_dash="dot", line_color=BASE_GREY)
        fig.update_layout(title="Publications per year (sample)", yaxis_title="Papers")
        st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
        sh = D["share"].loc[t]
        fig = px.line(x=YEARS, y=sh.values, markers=True, labels={"x": "Year", "y": "% of AI papers"},
                      title="Share of all sampled AI papers", color_discrete_sequence=[ACCENT])
        fig.update_traces(line_width=2, marker_size=7, hovertemplate="%{x}: %{y:.2f}%<extra></extra>")
        st.plotly_chart(style(fig, 280, legend=False), use_container_width=True)
        st.caption("Dotted line: topic model frozen after this year; later papers are assigned to existing topics.")
    with r:
        st.markdown("**Keywords (c-TF-IDF)**")
        st.markdown(" ".join(f"`{k}`" for k in info["keywords"]))
        st.markdown(f"NPMI coherence: **{info['npmi']:.3f}**")
        st.markdown("**Representative papers** (closest to centroid)")
        for p in info["representative_papers"]:
            st.markdown(f"- [{p['title']}](https://openalex.org/{p['openalex_id']}) ({p['year']})")
        st.markdown("**Dominant OpenAlex topics** (reference labels)")
        for name, s in info["dominant_openalex_topics"]:
            st.markdown(f"- {name} — {s:.0%}")
        st.markdown("**Semantically nearest topics** (centroid cosine)")
        for n, s in zip(info["neighbors"], info["neighbor_similarity"]):
            st.markdown(f"- {LABEL[n]} ({s:.2f})")
    with st.expander("Growth metrics by year"):
        f = D["features"]
        f = f[f["topic"] == t][["year", "count", "share", "growth_1", "share_growth_1", "volatility3",
                                "novelty", "cohesion", "oa_diversity", "neighbor_share_growth"]]
        st.dataframe(f.round(4), hide_index=True, use_container_width=True)
    with st.expander("Browse papers in this topic"):
        p = D["papers"]
        p = p[p["topic"] == t]
        yr = st.slider("Years", YEARS[0], YEARS[-1], (YEARS[0], YEARS[-1]))
        p = p[p["year"].between(*yr)].sort_values("sim_to_centroid", ascending=False)
        st.dataframe(p[["title", "year", "cited_by_count", "oa_topic", "sim_to_centroid"]].head(300),
                     hide_index=True, use_container_width=True)


def page_models():
    st.title("Model Comparison")
    st.markdown(
        "**Task.** For each topic and origin year *t*, predict next-year change in log share "
        "`y = ln share(t+1) − ln share(t)` using only information available at the end of *t*.  \n"
        f"**Evaluation.** Expanding-window rolling origin: test origins {S['test_origins']}; for each "
        "origin, models are trained on every earlier origin whose target is already observed. "
        "No random splits.")
    mr = D["model_results"]
    if mr is None:
        st.error("results/tables/model_results.csv missing - run the forecast stage.")
        return
    targets = {"share_h1": "Share growth, 1 year ahead (primary)", "share_h2": "Share growth, 2 years ahead",
               "count_h1": "Raw count growth, 1 year ahead"}
    tgt = st.radio("Target definition (sensitivity analysis)", list(targets), format_func=targets.get,
                   horizontal=True)
    m = mr[(mr["target"] == tgt) & ~mr["model"].str.startswith("ES component")].copy()
    m["name"] = m.apply(model_name, axis=1)
    m["kind"] = np.where(m["feature_set"].isin(["baseline", "ranking-only"]), "baseline / heuristic", "ML model")
    st.dataframe(m[["name", "kind", "MAE", "RMSE", "R2", "Spearman", "Precision@K", "n_test"]]
                 .sort_values("MAE", na_position="last").round(4), hide_index=True, use_container_width=True)
    st.caption("Precision@K: overlap between predicted and actual top-quartile growers per origin year "
               "(random ≈ 0.25). Spearman: rank correlation per origin year, averaged. "
               "Ranking-only rows (Emergence Score, count rank) produce rankings, not forecasts.")
    c1, c2 = st.columns(2)
    reg = m.dropna(subset=["MAE"]).sort_values("MAE")
    fig = px.bar(reg, x="MAE", y="name", orientation="h", color="kind",
                 color_discrete_map={"baseline / heuristic": BASE_GREY, "ML model": ACCENT},
                 title="MAE (lower is better)", labels={"name": ""})
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(marker_cornerradius=4, hovertemplate="%{y}<br>MAE %{x:.4f}<extra></extra>")
    c1.plotly_chart(style(fig, 440), use_container_width=True)
    rk = m.sort_values("Precision@K", ascending=False)
    fig = px.bar(rk, x="Precision@K", y="name", orientation="h", color="kind",
                 color_discrete_map={"baseline / heuristic": BASE_GREY, "ML model": ACCENT},
                 title="Precision@K, top-quartile growers (higher is better)", labels={"name": ""})
    fig.add_vline(x=0.25, line_dash="dot", line_color="#c94c4c", annotation_text="random",
                  annotation_position="bottom right")
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(marker_cornerradius=4, hovertemplate="%{y}<br>P@K %{x:.3f}<extra></extra>")
    c2.plotly_chart(style(fig, 440), use_container_width=True)

    bt = D["bootstrap_tests"]
    if bt and tgt in bt:
        st.subheader("Is the difference real? Paired cluster bootstrap over topics")
        b = pd.DataFrame(bt[tgt])
        b["comparison"] = b["model"] + " (" + b["feature_set"] + ") vs " + b["vs"]
        st.dataframe(b[["comparison", "mae_diff", "ci_low", "ci_high", "p_a_better"]].round(4),
                     hide_index=True, use_container_width=True)
        st.caption("mae_diff < 0 means the first method has lower error. If the 95% interval "
                   "[ci_low, ci_high] contains 0, the difference is not reliable.")
    rob = TAB / "robustness_results.csv"
    if rob.exists() and tgt == "share_h1":
        st.subheader("Robustness: sampling-noise control and number of topics")
        r = pd.read_csv(rob)
        noise = json.loads((TAB / "sampling_noise.json").read_text()) if (TAB / "sampling_noise.json").exists() else None
        if noise:
            st.markdown(
                f"Counts come from a 5% sample, so year-to-year share changes contain Poisson noise. An estimated "
                f"**{noise['noise_share_of_target_var']:.0%} of the target variance is sampling noise** "
                f"(noise-only MAE floor ≈ {noise['noise_mae_floor']:.3f}; best model {noise['model_mae']:.3f}). "
                "Because the year-*t* count appears in both the features and the target, models can profit from "
                "noise reverting. In the **split-half** experiment, features are computed from one random half of "
                "the papers and targets from the other, so their noise is independent.")
        r["name"] = r.apply(model_name, axis=1)
        exp = st.radio("Experiment", sorted(r["experiment"].unique(), key=lambda x: (not x.startswith("split"), x)),
                       horizontal=True)
        st.dataframe(r[r["experiment"] == exp][["name", "MAE", "R2", "Spearman", "Precision@K", "P@K_pvalue_vs_random"]]
                     .sort_values("Precision@K", ascending=False, na_position="last").round(4),
                     hide_index=True, use_container_width=True)
        sh = r[r["experiment"].str.startswith("split")].groupby("name")[["MAE", "Spearman", "Precision@K"]].mean()
        st.markdown("**Split-half, averaged over both directions**")
        st.dataframe(sh.sort_values("Precision@K", ascending=False).round(3), use_container_width=True)
        st.warning("Under the split-half control, ML ranking skill falls to roughly the level of the simple "
                   "3-year trend baseline, and semantic features add nothing measurable. Much of the main-"
                   "experiment advantage reflects predictable reversion of sampling noise, not early detection.")
    if D["preds"] is not None and tgt == "share_h1":
        st.subheader("Predicted vs actual (test origins)")
        p = D["preds"]
        opts = sorted({(r.model, r.feature_set) for r in p[["model", "feature_set"]].drop_duplicates().itertuples()})
        sel = st.selectbox("Model", opts, format_func=lambda x: f"{x[0]} ({x[1]})",
                           index=opts.index(("RandomForest", "temporal+semantic")) if ("RandomForest", "temporal+semantic") in opts else 0)
        q = p[(p["model"] == sel[0]) & (p["feature_set"] == sel[1])].copy()
        q["topic_label"] = q["topic"].map(LABEL)
        q["origin"] = q["year"].astype(str)
        fig = px.scatter(q, x="pred", y="target", color="origin", hover_name="topic_label",
                         color_discrete_sequence=PALETTE,
                         labels={"pred": "Predicted ln-share change", "target": "Actual ln-share change"})
        lim = [min(q["pred"].min(), q["target"].min()), max(q["pred"].max(), q["target"].max())]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=BASE_GREY, dash="dot"),
                                 name="perfect", hoverinfo="skip"))
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")), selector=dict(mode="markers"))
        st.plotly_chart(style(fig, 430), use_container_width=True)


def page_insights():
    st.title("Research Insights")
    tabs = st.tabs(["Feature importance", "Error analysis", "Topic-model drift & terminology", "Limitations"])
    with tabs[0]:
        fi = D["feature_importance"]
        if fi is not None:
            mdl = st.radio("Model", sorted(fi["model"].unique()), horizontal=True,
                           index=sorted(fi["model"].unique()).index("RandomForest"))
            f = fi[fi["model"] == mdl].sort_values("importance_mean")
            sem = {"novelty", "cohesion", "oa_diversity", "neighbor_share_growth"}
            f["group"] = np.where(f["feature"].isin(sem), "semantic", "temporal (count-based)")
            fig = px.bar(f, x="importance_mean", y="feature", error_x="importance_std", orientation="h",
                         color="group", color_discrete_map={"semantic": PALETTE[1], "temporal (count-based)": ACCENT},
                         title="Permutation importance on test years (Δ MAE when shuffled; mean ± sd over years)",
                         labels={"importance_mean": "Δ MAE", "feature": ""},
                         category_orders={"feature": f.sort_values("importance_mean", ascending=False)["feature"].tolist()})
            fig.update_traces(marker_cornerradius=4)
            st.plotly_chart(style(fig, 470), use_container_width=True)
            stab = (D["importance_stability"] or {}).get("importance_rank_stability_spearman", {})
            if mdl in stab:
                st.markdown(f"Rank stability of importances across test years (mean Spearman): **{stab[mdl]:.2f}**")
            st.info("Permutation importance measures how much *this model's* test error depends on a "
                    "feature. It is not causal, it is unstable with correlated features (e.g. growth_1 "
                    "and share_growth_1), and with ~60 test rows per year it is noisy.")
        rc = D["ridge_coefficients"]
        if rc is not None:
            with st.expander("Ridge standardised coefficients"):
                st.dataframe(rc.sort_values("std_coef", key=np.abs, ascending=False).round(4),
                             hide_index=True, use_container_width=True)
    with tabs[1]:
        err = D["error_analysis_rows"]
        es = D["error_analysis_summary"]
        if err is not None and es:
            st.markdown(f"Model analysed: **{es['best_model']} ({es['best_feature_set']})** — the ML model "
                        "with the highest Precision@K on the primary target. Status: whether the topic was "
                        "predicted / actually in the top growth quartile of its origin year.")
            g = err.groupby("status").agg(rows=("topic", "size"), median_count=("count", "median"),
                                          mean_volatility=("volatility3", "mean"),
                                          mean_abs_error=("abs_error", "mean")).round(3)
            st.dataframe(g, use_container_width=True)
            c1, c2 = st.columns(2)
            for col, status, title in [(c1, "FP", "False positives (predicted to surge, did not)"),
                                       (c2, "FN", "False negatives (surged, not predicted)")]:
                x = err[err["status"] == status].sort_values("abs_error", ascending=False)
                col.markdown(f"**{title}**")
                col.dataframe(x[["year", "label", "count", "pred", "target"]].round(3).head(15),
                              hide_index=True, use_container_width=True)
            for name, title in [("error_by_topic_size", "Error by topic size (quartiles of current-year count)"),
                                ("error_by_volatility", "Error by historical volatility")]:
                tb = D[name]
                if tb is not None:
                    st.markdown(f"**{title}** — `abs_error` = model, `base_error` = no-change baseline")
                    st.dataframe(tb.round(3), hide_index=True, use_container_width=True)
    with tabs[2]:
        dr = D["topic_fit_drift"]
        if dr is not None:
            fig = px.line(dr, x="year", y="pct_far_from_any_topic", markers=True,
                          title="% of papers far from their assigned topic centroid (below the 5th percentile of the fit period)",
                          labels={"pct_far_from_any_topic": "% of papers", "year": "Year"},
                          color_discrete_sequence=[ACCENT])
            fig.add_vline(x=S["topic_fit_end_year"] + 0.5, line_dash="dot", line_color=BASE_GREY,
                          annotation_text="topic model frozen")
            fig.update_traces(line_width=2, marker_size=7)
            st.plotly_chart(style(fig, 330, legend=False), use_container_width=True)
            st.caption("Rising values mean newer papers fit the frozen topics less well - new research "
                       "directions are absorbed into the nearest old topic.")
        cs1, cs2 = TAB / "case_study_llm_topics.csv", TAB / "case_study_llm_predictions.csv"
        if cs1.exists() and cs2.exists():
            st.markdown("**Case study — where did LLM papers (2023–2025) go under the 2021 topic model?**")
            st.dataframe(pd.read_csv(cs1).round(3), hide_index=True, use_container_width=True)
            st.markdown("**Random Forest predictions for the 3 topics absorbing most LLM papers** "
                        "(rank 1 = fastest predicted / actual growth among 60 topics)")
            st.dataframe(pd.read_csv(cs2).round(3), hide_index=True, use_container_width=True)
            st.caption("The machine-reading topic grew strongly every year from 2022, yet the model ranked it "
                       "in the bottom half: count-history models miss paradigm shifts.")
        tm = D["terminology_by_year"]
        if tm is not None:
            long = tm.melt(id_vars=tm.columns[0], var_name="term", value_name="pct")
            long = long.rename(columns={tm.columns[0]: "year"})
            fig = px.line(long, x="year", y="pct", color="term", markers=True, color_discrete_sequence=PALETTE,
                          title="Terminology change: % of papers mentioning a term (title+abstract)",
                          labels={"pct": "% of papers", "year": "Year"})
            fig.update_traces(line_width=2, marker_size=6)
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(style(fig, 420), use_container_width=True)
        ct = D["citations_by_year"]
        if ct is not None:
            fig = px.bar(ct, x=ct.columns[0], y="median", color_discrete_sequence=[ACCENT],
                         title="Median citations by publication year (why citations are NOT used as features)",
                         labels={"median": "Median citations", ct.columns[0]: "Year"})
            fig.update_traces(marker_cornerradius=4)
            st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
    with tabs[3]:
        lim = ROOT / "docs" / "limitations.md"
        st.markdown(lim.read_text() if lim.exists() else "See README → Limitations.")


def page_method():
    st.title("Methodology")
    doc = ROOT / "docs" / "methodology.md"
    st.markdown(doc.read_text() if doc.exists() else "docs/methodology.md not found.")
    st.subheader("Topic-model diagnostics")
    ks, cm = D["k_sweep"], D["cluster_method_comparison"]
    if ks is not None:
        st.markdown("**Choice of k** (embedding K-Means, fitted on papers ≤ "
                    f"{S['topic_fit_end_year']})")
        st.dataframe(ks.round(4), hide_index=True, use_container_width=True)
    if cm is not None:
        st.markdown("**Representation comparison at the chosen k (H1)**")
        st.dataframe(cm.round(4), hide_index=True, use_container_width=True)
    p = D["papers"].dropna(subset=["x"])
    if len(p):
        st.markdown("**2-D map of a 6,000-paper sample** (t-SNE of embeddings — for visual "
                    "orientation only; distances in t-SNE are not meaningful globally)")
        hl = st.multiselect("Highlight topics (max 8)", sorted(TOPICS), format_func=lambda t: LABEL[t],
                            default=D["emergence"].index[:3].tolist(), max_selections=8)
        p = p.assign(group=np.where(p["topic"].isin(hl), p["topic"].map(LABEL), "other topics"))
        cmap = {LABEL[t]: PALETTE[i] for i, t in enumerate(hl)}
        cmap["other topics"] = "rgba(160,160,160,0.25)"
        fig = px.scatter(p, x="x", y="y", color="group", hover_name="title", color_discrete_map=cmap,
                         hover_data={"x": False, "y": False, "year": True, "group": False},
                         category_orders={"group": [LABEL[t] for t in hl] + ["other topics"]})
        fig.update_traces(marker=dict(size=4))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(style(fig, 560), use_container_width=True)
    eda = D["eda_per_year"]
    if eda is not None:
        with st.expander("Data summary per year"):
            st.dataframe(eda.round(4), hide_index=True, use_container_width=True)
            st.json(D["eda_missingness"] or {})
            st.json(S["cleaning"])


{"Overview": page_overview, "Research Trends": page_trends, "Topic Explorer": page_explorer,
 "Model Comparison": page_models, "Research Insights": page_insights, "Methodology": page_method}[page]()
