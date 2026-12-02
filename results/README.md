# Results

All files here are produced by `python run_pipeline.py` and are committed so the
dashboard can run without re-executing the pipeline.

## `dashboard/` (read by `app.py`)
| File | Contents |
|---|---|
| `summary.json` | Collection log, cleaning log, topic-model settings |
| `topics.json` | Per topic: auto label, keywords, size, representative papers, dominant OpenAlex topics, NPMI, seed stability, nearest topics |
| `topic_counts.csv`, `year_totals.csv` | Topic × year paper counts in the sample; papers per year |
| `topic_year_features.csv` | All temporal + semantic features per topic-year |
| `emergence_scores.csv` | Emergence Score (2025) with raw and percentile components |
| `trajectories.csv` | Rule-based trajectory class per topic |
| `papers_light.parquet` | Title, year, topic, similarity to centroid, t-SNE coordinates (no abstracts) |

## `tables/`
| File | Contents |
|---|---|
| `cleaning_log.json`, `eda_*.{csv,json}` | Cleaning steps, per-year statistics, missingness |
| `k_sweep.csv`, `cluster_method_comparison.csv`, `final_topic_model.json` | Topic-model selection and H1 comparison |
| `model_results.csv` | All forecasting results (3 target definitions × baselines/models/feature sets) |
| `predictions_*.parquet` | Every test prediction (topic, origin year, target, prediction) |
| `bootstrap_tests.json` | Paired cluster-bootstrap CIs for MAE differences |
| `feature_importance*.csv`, `ridge_coefficients.csv`, `importance_stability.json` | Explainability |
| `error_analysis_*.{csv,json}`, `error_by_*.csv` | FP/FN analysis, errors by size/volatility |
| `topic_fit_drift.csv`, `terminology_by_year.csv`, `citations_by_year.csv` | Limitation analyses |

## `figures/`
Static PNGs used in the README (EDA, k sweep, method comparison, trends, model comparison,
feature importance, topic-model drift).

`findings.md` contains the written interpretation of these results.
