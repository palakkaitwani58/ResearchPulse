"""Generate the four analysis notebooks from code (keeps them reviewable in git).

Usage::

    python scripts/build_notebooks.py          # writes notebooks/*.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

The notebooks read the outputs of `run_pipeline.py`; they do not retrain anything
expensive, so they execute in well under a minute each.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
OBS = ROOT / "notebooks" / "observations"

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
import config
T, D, F = config.TABLE_DIR, config.RESULTS_DIR / "dashboard", config.FIG_DIR
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)"""


def obs(name):
    p = OBS / f"{name}.md"
    return p.read_text() if p.exists() else "_Observations: see README._"


def nb(cells):
    n = nbf.v4.new_notebook()
    n["cells"] = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1])
                  for c in cells]
    n["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


NOTEBOOKS = {
    "01_data_exploration.ipynb": [
        ("md", "# 01 · Data exploration\nOpenAlex AI-subfield sample (2013–2025): collection, cleaning, missingness, document lengths, field growth."),
        ("code", SETUP),
        ("code", "log = json.loads((config.RAW_DIR / 'collection_log.json').read_text())\n"
                 "print('Access date:', log['access_date_utc']); print('Filters:', log['filters'])\n"
                 "pd.DataFrame(log['per_year']).T"),
        ("code", "print(json.dumps(json.loads((T/'cleaning_log.json').read_text()), indent=1))\n"
                 "json.loads((T/'eda_missingness.json').read_text())"),
        ("code", "per_year = pd.read_csv(T/'eda_per_year.csv'); per_year"),
        ("code", "display(Image(F/'eda_population_per_year.png')); display(Image(F/'eda_abstract_length.png')); display(Image(F/'eda_type_mix.png'))"),
        ("code", "top = pd.read_csv(T/'eda_top_openalex_topics.csv', index_col=0)\n"
                 "share = top.div(per_year.set_index('year')['papers'], axis=1) * 100\n"
                 "ax = share.T[share.T.columns[:8]].plot(figsize=(9,4), marker='o', ms=3)\n"
                 "ax.set(ylabel='% of sampled papers', title='Largest OpenAlex topics: share over time'); ax.legend(fontsize=7, bbox_to_anchor=(1,1))"),
        ("code", "cit = pd.read_csv(T/'citations_by_year.csv'); cit"),
        ("md", obs("01")),
    ],
    "02_topic_discovery.ipynb": [
        ("md", "# 02 · Topic discovery\nSentence embeddings + K-Means (fitted on papers ≤ 2021), compared with TF-IDF and LSA baselines (H1)."),
        ("code", SETUP),
        ("code", "sweep = pd.read_csv(T/'k_sweep.csv'); display(sweep); display(Image(F/'topics_k_sweep.png'))"),
        ("code", "comp = pd.read_csv(T/'cluster_method_comparison.csv'); display(comp); display(Image(F/'topics_method_comparison.png'))"),
        ("code", "topics = json.loads((D/'topics.json').read_text())\n"
                 "tt = pd.DataFrame([{k: t[k] for k in ['topic','label','n_papers','npmi','stability_jaccard']} | "
                 "{'top_openalex_topic': t['dominant_openalex_topics'][0][0]} for t in topics])\n"
                 "tt.sort_values('n_papers', ascending=False)"),
        ("code", "for t in sorted(topics, key=lambda t: -t['n_papers'])[:5]:\n"
                 "    print(f\"T{t['topic']} {t['label']}  (n={t['n_papers']})\\n  keywords: {', '.join(t['keywords'])}\")\n"
                 "    for p in t['representative_papers'][:3]: print('   -', p['title'], p['year'])"),
        ("code", "lt = pd.read_parquet(D/'papers_light.parquet').dropna(subset=['x'])\n"
                 "fig, ax = plt.subplots(figsize=(7,6)); ax.scatter(lt.x, lt.y, c=lt.topic, cmap='tab20', s=2, alpha=.6)\n"
                 "ax.set_title('t-SNE of 6,000 sampled paper embeddings (visual aid only)'); ax.axis('off')"),
        ("code", "print('Correlation between topic size and stability:', tt[['n_papers','stability_jaccard']].corr().iloc[0,1].round(3))\n"
                 "tt.sort_values('stability_jaccard').head(8)"),
        ("md", obs("02")),
    ],
    "03_temporal_analysis.ipynb": [
        ("md", "# 03 · Temporal analysis and Emergence Score\nTopic shares over time, trajectory classes (H2) and the transparent Emergence Score."),
        ("code", SETUP),
        ("code", "counts = pd.read_csv(D/'topic_counts.csv', index_col=0); counts.columns = counts.columns.astype(int)\n"
                 "totals = pd.read_csv(D/'year_totals.csv', index_col=0)['papers']\n"
                 "share = counts.div(totals, axis=1)*100\n"
                 "print('Topics:', len(counts), '| median papers per topic-year:', int(counts.stack().median()))\n"
                 "print('Topic-years with < 10 papers:', f\"{(counts < 10).to_numpy().mean():.1%}\")"),
        ("code", "em = pd.read_csv(D/'emergence_scores.csv', index_col=0)\n"
                 "em[['label','emergence_score','recent_growth','share_change','consistency','recent_volume']].head(12).round(3)"),
        ("code", "display(Image(F/'trends_top_emerging.png')); display(Image(F/'trends_bottom.png'))"),
        ("code", "traj = pd.read_csv(D/'trajectories.csv'); display(traj['trajectory'].value_counts())\n"
                 "traj.sort_values('slope_2021_2025', ascending=False).head(10).round(3)"),
        ("code", "# Sensitivity of the ranking to the weights: Spearman between default and equal weights\n"
                 "from src.emergence_scoring import emergence_score\n"
                 "from scipy.stats import spearmanr\n"
                 "a = emergence_score(counts, totals, config.END_YEAR)\n"
                 "alts = {'equal': dict.fromkeys(config.EMERGENCE_WEIGHTS, 0.25),\n"
                 "        'growth only': {'recent_growth': 1.0, 'share_change': 0, 'consistency': 0, 'recent_volume': 0},\n"
                 "        'no volume': {'recent_growth': .4, 'share_change': .35, 'consistency': .25, 'recent_volume': 0}}\n"
                 "for name, w in alts.items():\n"
                 "    b = emergence_score(counts, totals, config.END_YEAR, weights=w)\n"
                 "    top_a, top_b = set(a.index[:10]), set(b.index[:10])\n"
                 "    print(f\"{name:12s} Spearman={spearmanr(a['emergence_score'], b.loc[a.index,'emergence_score']).statistic:.3f}  top-10 overlap={len(top_a & top_b)}/10\")"),
        ("code", "for w in [2, 3, 4]:\n"
                 "    b = emergence_score(counts, totals, config.END_YEAR, window=w)\n"
                 "    print(f'window={w}: top-10 overlap with W=3:', len(set(a.index[:10]) & set(b.index[:10])))"),
        ("md", obs("03")),
    ],
    "04_model_evaluation.ipynb": [
        ("md", "# 04 · Forecasting experiment, explainability and error analysis\nRolling-origin evaluation of next-year topic share growth (H3, H4)."),
        ("code", SETUP),
        ("code", "mr = pd.read_csv(T/'model_results.csv')\n"
                 "mr[mr.target=='share_h1'].sort_values('MAE').round(4)"),
        ("code", "display(Image(F/'model_comparison.png'))"),
        ("code", "bt = json.loads((T/'bootstrap_tests.json').read_text())\n"
                 "pd.DataFrame(bt['share_h1']).round(4)"),
        ("code", "# Sensitivity to the target definition\n"
                 "piv = mr[~mr.model.str.startswith('ES component')].pivot_table(index=['model','feature_set'], columns='target', values=['MAE','Precision@K'])\n"
                 "piv.round(3)"),
        ("code", "# Leakage sanity check: every training row's target year is <= the test origin\n"
                 "p = pd.read_parquet(T/'predictions_share_h1.parquet')\n"
                 "print(p.groupby('year')['n_train'].first())\n"
                 "print('test origins:', sorted(p.year.unique()))"),
        ("code", "# Per-origin precision@K for the best model vs baselines\n"
                 "from src.evaluation import precision_at_k, k_for\n"
                 "rows=[]\n"
                 "for (m, fs, y), g in p.groupby(['model','feature_set','year']):\n"
                 "    rows.append({'model': f'{m} ({fs})', 'year': y, 'P@K': precision_at_k(g.target, g.pred, k_for(len(g)))})\n"
                 "pd.DataFrame(rows).pivot(index='model', columns='year', values='P@K').round(2)"),
        ("code", "fi = pd.read_csv(T/'feature_importance.csv')\n"
                 "display(fi[fi.model=='RandomForest'].sort_values('importance_mean', ascending=False).round(4))\n"
                 "display(Image(F/'feature_importance_rf.png'))\n"
                 "print(json.loads((T/'importance_stability.json').read_text()))\n"
                 "pd.read_csv(T/'ridge_coefficients.csv').round(4)"),
        ("code", "err = pd.read_csv(T/'error_analysis_rows.csv')\n"
                 "display(err.groupby('status')[['count','volatility3','abs_error']].mean().round(3))\n"
                 "display(err[err.status=='FP'].sort_values('abs_error', ascending=False)[['year','label','count','pred','target']].head(8).round(3))\n"
                 "err[err.status=='FN'].sort_values('abs_error', ascending=False)[['year','label','count','pred','target']].head(8).round(3)"),
        ("code", "display(pd.read_csv(T/'error_by_topic_size.csv').round(3)); display(pd.read_csv(T/'error_by_volatility.csv').round(3))"),
        ("code", "display(pd.read_csv(T/'topic_fit_drift.csv').round(3)); display(Image(F/'topic_fit_drift.png'))\n"
                 "pd.read_csv(T/'terminology_by_year.csv', index_col=0).round(2)"),
        ("md", obs("04")),
    ],
}

if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nbf.write(nb(cells), NB / name)
        print("wrote", NB / name)
