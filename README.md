# ResearchPulse

**Machine learning and NLP for discovering emerging scientific research trends through semantic topic discovery and temporal analysis.**

ResearchPulse collects a reproducible random sample of 42,051 Artificial-Intelligence papers (2013–2025) from OpenAlex. It discovers research topics with sentence embeddings, tracks how each topic's share of the field evolves, and tests whether a topic's next-year growth can be forecast from information available beforehand. All results feed an interactive Streamlit dashboard.

> **Research question.** Can semantic information from scientific papers, combined with temporal publication patterns, identify emerging research topics earlier than publication-count-based approaches?

**Short answer from this study:** semantic embeddings helped to *define* coherent topics, but they did **not** measurably improve *forecasting* topic growth beyond publication-count features. Once sampling noise is controlled, ML forecasts were no better than simple trend extrapolation. See [Results](#results) and [Limitations](#limitations).

---

## Contents
1. [Why it matters](#why-it-matters) · 2. [Data](#data) · 3. [Method](#method) · 4. [Results](#results) · 5. [Limitations](#limitations) · 6. [Reproduce](#reproduce) · 7. [Dashboard & deployment](#dashboard--deployment) · 8. [Repository layout](#repository-layout) · 9. [Future work](#future-work)

## Why it matters
Funding bodies, journals and researchers want to know which directions are gaining momentum before that is obvious. The usual approach counts publications per keyword or category. That method depends on fixed vocabularies and reacts only after growth has happened. This project asks whether *semantic* representations of what papers are about add early-warning value. It also checks rigorously whether apparent predictive skill is real.

## Data
| | |
|---|---|
| Source | [OpenAlex](https://openalex.org) works API — metadata released under **CC0**; no API key required |
| Access date | 2026-12-01 (UTC), logged in [`data/raw/collection_log.json`](data/raw/collection_log.json) |
| Population | primary topic in subfield **Artificial Intelligence (1702)**, English, has abstract, type article / preprint / conference paper, 2013–2025 — **851,101 works** |
| Sample | seeded random **5 % per year** (`sample`, `seed=42+year`) → 42,556 records, **42,051 after cleaning** |
| Fields used | title, abstract (reconstructed from inverted index), publication year/date, type, OpenAlex topic, citation count (descriptive only) |

The population grows from 31,272 works (2013) to 152,661 (2025). Because the sampling fraction is the same every year, topic **shares** in the sample are unbiased estimates of population shares. Cleaning removed 421 abstracts under 30 words, 13 over 1,000 words, 69 duplicate titles, 3 missing titles and 1 boilerplate abstract ([`cleaning_log.json`](results/tables/cleaning_log.json)). Missingness after filtering: DOI 8.2 %; about 18 % of dates are 1 January (year-only precision), so yearly granularity is used.

## Method
Full details: [`docs/methodology.md`](docs/methodology.md).

```
OpenAlex API ─► cleaning ─► MiniLM sentence embeddings ─► K-Means (k=60, fitted on ≤2021 only)
                                                               │
                         topic × year counts / shares ◄────────┘
                                   │
        temporal features (lags, growth, volatility, recent-vs-history …)
      + semantic features (novelty, cohesion, category diversity, neighbour growth)
                                   │
   rolling-origin forecasting of next-year share growth (test origins 2021–2024)
   baselines · Ridge · Random Forest · HistGradientBoosting · Emergence Score
                                   │
       bootstrap tests · split-half noise control · k sensitivity · error analysis
```

**Hypotheses**
* **H1:** Semantic clustering produces more coherent topics than keyword (TF-IDF) clustering.
* **H2:** Topics follow different temporal trajectories.
* **H3:** Historical topic features predict next-year growth better than naive baselines.
* **H4:** Adding semantic features to count-based features improves prediction.

**Key design decisions**
* *Leakage prevention:* the topic model is fitted only on papers up to 2021, the start of the test period. All features are backward-looking (a unit test perturbs future data and checks that past features don't change). Each training set contains only targets observed by the forecast origin. Citation counts are excluded from features because they are measured in 2026.
* *Target:* `ln share(t+1) − ln share(t)`. Shares are used because the field grew about 5×. Sensitivity targets are 2-year share growth and 1-year raw-count growth.
* *Evaluation:* expanding-window rolling origin, with no random splits. Metrics are MAE / RMSE / R², plus Spearman ρ and Precision@K for the top-quartile growers (random = 0.25). Uncertainty comes from a paired cluster bootstrap over topics and a simulation p-value of Precision@K against random ranking.
* *Noise control:* features from one random half of the papers, targets from the other half.
* *Emergence Score:* a transparent weighted percentile score combining recent share growth (0.35), recent-vs-historical share (0.30), growth consistency (0.20) and recent volume (0.15). Weights were set a priori and are configurable in `config.py`.
* *Automated vs. manual:* collection, cleaning, clustering, keyword extraction, **topic labels (top-3 c-TF-IDF keywords)** and all experiments are automated. Manual choices are limited to the documented configuration values.

## Results
All numbers below are taken from files in [`results/tables`](results/tables); the dashboard reads the same files.

### H1 — topic discovery (k = 60)
| Representation | NPMI coherence | NMI vs OpenAlex topics | ARI vs OpenAlex | Seed stability (ARI) |
|---|---|---|---|---|
| **Sentence embeddings (MiniLM)** | **0.208** | **0.665** | **0.414** | 0.62 |
| LSA (TF-IDF + SVD) | 0.207 | 0.577 | 0.336 | **0.71** |
| TF-IDF | 0.195 | 0.563 | 0.280 | 0.36 |

k = 60 maximised NPMI in a sweep over k ∈ {20, 30, 40, 60, 80} ([`k_sweep.csv`](results/tables/k_sweep.csv)). **H1 is partly supported.** Embeddings agree much better with OpenAlex's independent labels, but coherence is tied and LSA is more stable. OpenAlex labels are themselves model-generated, so they are a reference rather than ground truth.

![method comparison](results/figures/topics_method_comparison.png)

### H2 — trajectories
Of the 60 topics, 24 are stable, 21 are declining in share, 8 show sustained growth, 5 rose then declined (e.g. Twitter sentiment, speech synthesis, facial-expression recognition) and 2 grew only recently. The top 2025 Emergence Scores belong to topics on AI and society, AI ethics, machine reading/long-context language models, federated learning, clinical ML and dialogue systems. The lowest belong to fuzzy systems, Kalman filtering, fuzzy clustering, ontologies and particle-swarm optimisation. **H2 is supported (descriptively).**

![top emerging](results/figures/trends_top_emerging.png)

### H3 / H4 — forecasting next-year share growth (test origins 2021–2024, 240 predictions)
| Method | Features | MAE ↓ | R² | Spearman ↑ | Precision@K ↑ |
|---|---|---|---|---|---|
| No-change baseline | – | 0.191 | −0.03 | – | – |
| 3-year trend baseline | – | 0.211 | −0.23 | 0.08 | 0.28 |
| Momentum baseline | – | 0.296 | −1.45 | −0.25 | 0.18 |
| Emergence Score (ranking only) | – | – | – | 0.12 | 0.28 |
| Ridge | temporal | 0.180 | 0.09 | 0.39 | 0.47 |
| Ridge | temporal + semantic | 0.178 | 0.11 | 0.37 | 0.47 |
| Random Forest | temporal | 0.179 | 0.09 | 0.33 | 0.48 |
| Random Forest | temporal + semantic | **0.177** | **0.12** | 0.35 | **0.48** |
| HistGradientBoosting | temporal + semantic | **0.176** | 0.10 | 0.33 | 0.37 |

* **Main experiment:** ML models rank topics far better than chance (Precision@K 0.48, p < 0.001) and reduce MAE by about 7 % compared with the no-change baseline (the bootstrap 95 % CI of the difference excludes 0 for both Random Forest variants and for Ridge and HGB with temporal + semantic features, but not for HGB or Ridge with temporal features only).
* **But most of the target is noise:** about **61 % of the target variance is Poisson sampling noise** (estimated noise-only MAE floor 0.148). The negative coefficient on last-year growth shows that models exploit noise reverting.
* **Split-half control** (independent noise in features and target): ML Precision@K falls to 0.27–0.34 and Spearman to 0.09–0.16. The 3-year trend baseline reaches Precision@K 0.34 and Spearman 0.20. **H3 is supported only in the naive setup.** Under the noise control, ML is no better than trend extrapolation.
* **H4 is not supported:** semantic features change MAE by only 0.001–0.003 (CIs include 0) and add nothing in the split-half control. The dominant feature is the count-based `recent_vs_hist`.
* **Emergence Score:** weak one year ahead, but useful two years ahead (Precision@K 0.38, Spearman 0.38, p = 0.02).
* **Robustness to k:** k = 40 and k = 80 give the same qualitative picture ([`robustness_results.csv`](results/tables/robustness_results.csv)).

![model comparison](results/figures/model_comparison.png)

### Error analysis highlights
* Errors are largest for small topics (MAE 0.24 in the smallest quartile vs 0.11 in the largest) and for volatile topics.
* **The LLM wave is a false negative.** Papers mentioning "large language model(s)/LLM" rose from 0.14 % (2021) to 19.3 % (2025). The frozen 2021 topic model has no LLM topic, so 29 % of these papers fall into *machine reading/QA* and 11 % into *dialogue*. The model predicted the machine-reading topic would decline in every test year while it actually grew 15–18 % per year.
* The share of papers far from every topic centroid rises after the model is frozen (3.8 % → 5.4 %), which shows topic drift.

**Overall conclusion.** In this setting, semantic information was valuable for defining research topics, but not for forecasting their growth beyond publication counts. Detecting genuinely new directions probably requires dynamic topic models and larger samples. These conclusions apply to this dataset and setup, and the study is exploratory rather than peer-reviewed.

## Limitations
See [`docs/limitations.md`](docs/limitations.md). In brief: 5 % sampling noise; only 13 yearly time points and 4 test years; the topic model is frozen in 2021 to avoid leakage, so new paradigms are absorbed into old topics; K-Means instability (per-topic Jaccard 0.11–0.97); cryptic automatic labels; OpenAlex coverage and classification bias; publication count is an imperfect proxy for importance; feature importance is noisy (rank stability 0.26–0.32) and not causal.

## Reproduce
Tested with Python 3.13 on Linux (4 CPU cores, no GPU). The pipeline runs in about 30 minutes on CPU, mostly embedding.

```bash
git clone https://github.com/palakkaitwani58/ResearchPulse.git
cd ResearchPulse
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-pipeline.txt
```

```bash
python -m src.data_collection        # ~5 min, writes data/raw/ (optionally: export OPENALEX_EMAIL=you@example.org)
```

```bash
python run_pipeline.py --stages preprocess eda      # cleaning + exploratory analysis only
```

```bash
python run_pipeline.py --stages embed topics temporal   # embeddings (~15 min CPU), topics, time series
```

```bash
python run_pipeline.py --stages forecast explain errors robustness export   # experiments + dashboard files
```

```bash
python run_pipeline.py               # or simply run every stage in order
```

```bash
pytest                               # 23 unit/leakage/consistency tests
```

```bash
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Stages: `preprocess → eda → embed → topics → temporal → forecast → explain → errors → robustness → export`. Every stage reads the previous stage's outputs from disk. Seeds are fixed (`config.RANDOM_SEED = 42`). OpenAlex changes over time, so a new collection will differ slightly from the logged snapshot; the committed `results/` reflect the 2026-12-01 snapshot.

## Dashboard & deployment
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pages: **Overview · Research Trends** (searchable, filterable ranking) **· Topic Explorer** (keywords, representative papers, history, neighbours) **· Model Comparison** (all targets, bootstrap tests, robustness) **· Research Insights** (feature importance, error analysis, drift, LLM case study, limitations) **· Methodology**. The app reads only the small committed files in `results/` (about 4 MB). It needs neither the raw data nor the ML libraries.

**Deploy on Streamlit Community Cloud**
1. Sign in at <https://share.streamlit.io> with GitHub and authorise access to the repository.
2. Click **Create app → Deploy a public app from GitHub**, then choose repository `palakkaitwani58/ResearchPulse`, the branch that contains this code, and main file `app.py`.
3. Click **Deploy**. `requirements.txt` installs only Streamlit, pandas, numpy, plotly and pyarrow.

## Repository layout
```
app.py                  Streamlit dashboard
config.py               all settings (filters, k, weights, splits, seeds)
run_pipeline.py         stage orchestrator
src/
  data_collection.py    OpenAlex sampling (seeded, rate-limited, retries)
  preprocessing.py      abstract reconstruction, cleaning, validation
  embeddings.py         MiniLM embeddings (ID-keyed cache), TF-IDF baseline
  clustering.py         K-Means, NPMI, NMI/ARI, stability
  topic_analysis.py     c-TF-IDF keywords, labels, representative papers
  temporal_features.py  leakage-safe topic-year features and targets
  emergence_scoring.py  transparent Emergence Score
  modeling.py           baselines, models, rolling-origin forecasting
  evaluation.py         metrics, Precision@K, bootstrap, noise estimate
  visualization.py      static figures
notebooks/              01 data · 02 topics · 03 temporal · 04 models (executed)
tests/                  preprocessing, temporal features/leakage, scoring, modeling
docs/                   methodology.md, limitations.md
data/                   README + collection log (raw data is regenerated, not committed)
results/                dashboard/ data, tables/, figures/, findings.md
```

## Future work
* Dynamic topic modelling: re-fit topics yearly and link them over time, so new directions get their own topic.
* Use the full population or a larger sample, and monthly granularity where dates allow, to reduce sampling noise.
* Domain-specific embeddings (e.g. SPECTER2) and citation-network features computed point-in-time.
* External validation against expert-curated lists of emerging topics.

## License
Code: MIT (see `LICENSE`). Data: OpenAlex metadata, CC0.
