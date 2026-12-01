"""Static (matplotlib) figures saved to results/figures for the README/report.

The dashboard uses interactive Plotly versions of the same data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

BLUE, ORANGE, GREY, GREEN, RED = "#2a6fdb", "#e8833a", "#8a8f98", "#2f9e6e", "#c94c4c"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def _save(fig, name: str) -> Path:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def papers_per_year(log: dict) -> Path:
    years = sorted(int(y) for y in log["per_year"])
    pop = [log["per_year"][str(y)]["population"] for y in years]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(years, pop, color=BLUE)
    ax.set(title="OpenAlex AI-subfield works with English abstracts (population)",
           xlabel="Publication year", ylabel="Works")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    return _save(fig, "eda_population_per_year")


def abstract_lengths(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].hist(df["abstract_words"], bins=60, color=BLUE)
    axes[0].set(title="Abstract length", xlabel="Words", ylabel="Papers")
    med = df.groupby("year")["abstract_words"].median()
    axes[1].plot(med.index, med.values, marker="o", color=BLUE)
    axes[1].set(title="Median abstract length by year", xlabel="Year", ylabel="Words")
    return _save(fig, "eda_abstract_length")


def type_mix(df: pd.DataFrame) -> Path:
    ct = pd.crosstab(df["year"], df["type"], normalize="index")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bottom = np.zeros(len(ct))
    for col, colr in zip(ct.columns, [BLUE, ORANGE, GREEN, GREY]):
        ax.bar(ct.index, ct[col], bottom=bottom, label=col, color=colr)
        bottom += ct[col].values
    ax.set(title="Document type mix by year", xlabel="Year", ylabel="Share of papers")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _save(fig, "eda_type_mix")


def k_sweep(sweep: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, col, title in zip(axes, ["silhouette", "npmi", "nmi_vs_openalex"],
                              ["Silhouette (cosine)", "NPMI coherence", "NMI vs OpenAlex topics"]):
        ax.plot(sweep["k"], sweep[col], marker="o", color=BLUE)
        ax.axvline(config.N_TOPICS, color=GREY, ls="--", lw=1)
        ax.set(title=title, xlabel="k")
    return _save(fig, "topics_k_sweep")


def method_comparison(comp: pd.DataFrame) -> Path:
    metrics = ["npmi", "diversity", "nmi_vs_openalex", "stability_ari"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    colors = [BLUE if m == "embedding" else GREY for m in comp["method"]]
    for ax, m in zip(axes, metrics):
        ax.bar(comp["method"], comp[m], color=colors)
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=30)
    return _save(fig, "topics_method_comparison")


def top_topic_trends(counts: pd.DataFrame, totals: pd.Series, labels: dict, topics: list[int],
                     name: str, title: str) -> Path:
    share = counts.div(totals, axis=1) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    for t in topics:
        ax.plot(share.columns, share.loc[t], marker="o", ms=3, label=f"T{t}: {labels[t]}")
    ax.set(title=title, xlabel="Year", ylabel="% of sampled AI papers")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return _save(fig, name)


def model_comparison(summary: pd.DataFrame) -> Path:
    s = summary.copy()
    s["name"] = s["model"] + np.where(s["feature_set"].isin(["baseline", "ranking-only"]), "",
                                      " (" + s["feature_set"] + ")")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    reg = s.dropna(subset=["MAE"]).sort_values("MAE")
    axes[0].barh(reg["name"], reg["MAE"],
                 color=[GREY if f == "baseline" else BLUE for f in reg["feature_set"]])
    axes[0].invert_yaxis()
    axes[0].set(title="MAE of next-year log share growth (lower is better)", xlabel="MAE")
    rk = s.sort_values("Precision@K", ascending=False)
    axes[1].barh(rk["name"], rk["Precision@K"],
                 color=[GREY if f in ("baseline", "ranking-only") else BLUE for f in rk["feature_set"]])
    axes[1].invert_yaxis()
    axes[1].axvline(0.25, color=RED, ls="--", lw=1, label="random ranking")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].set(title="Precision@K for top-quartile growth (higher is better)", xlabel="Precision@K")
    return _save(fig, "model_comparison")


def feature_importance(imp: pd.DataFrame, name: str = "feature_importance") -> Path:
    imp = imp.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"],
            color=BLUE, ecolor=GREY)
    ax.set(title="Permutation importance (increase in MAE), mean ± sd across test years",
           xlabel="Δ MAE when feature is shuffled")
    return _save(fig, name)


def ood_distance(df_year: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.plot(df_year["year"], df_year["mean_sim"], marker="o", color=BLUE)
    ax.axvline(config.TOPIC_FIT_END_YEAR + 0.5, color=GREY, ls="--", lw=1)
    ax.text(config.TOPIC_FIT_END_YEAR + 0.6, ax.get_ylim()[0], "topic model\nfrozen", fontsize=8,
            va="bottom", color=GREY)
    ax.set(title="Mean cosine similarity of papers to their assigned topic centroid",
           xlabel="Year", ylabel="Cosine similarity")
    return _save(fig, "topic_fit_drift")
