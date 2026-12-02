## 1. Data source and collection

* **Source:** OpenAlex works API (CC0 metadata). Chosen over arXiv (only preprints, CS
  categories are self-assigned) and Semantic Scholar (bulk access needs an API key)
  because it needs no authentication, supports **seeded random sampling**, and provides
  abstracts, dates, citation counts and an independent topic classification.
* **Population:** works whose OpenAlex *primary topic* lies in the subfield
  **Artificial Intelligence (1702)**, English, with an abstract, of type article,
  preprint or conference paper, published 2013–2025.
* **Sampling:** for each year *y*, the number of matching works *N_y* is queried, and a
  seeded random sample of `round(0.05·N_y)` works is drawn (`seed = 42 + y`). A constant
  sampling fraction makes the sample's topic shares unbiased estimates of the
  population's.
* **Automated vs manual:** collection, cleaning, clustering, labelling and all
  experiments are automated. Manual decisions are limited to configuration choices in
  `config.py` (filters, years, k, weights, thresholds), each documented here.

## 2. Cleaning

Abstracts are reconstructed from OpenAlex's inverted index; HTML entities/tags and
whitespace are normalised (original text kept in the raw file). Records are removed if
title or abstract is empty, the year is unparseable or outside 2013–2025, the abstract
is boilerplate, or the abstract has < 30 or > 1,000 words. Duplicates are removed by
OpenAlex ID, DOI and normalised title (invalid records are removed first so a valid copy
is never discarded). Counts for each step are in `results/tables/cleaning_log.json`.

## 3. Semantic representation

`title + ". " + abstract` is embedded with **all-MiniLM-L6-v2** (Sentence-Transformers,
384-d, L2-normalised; inputs truncated at 256 word pieces). It is a widely used,
CPU-friendly general-purpose model; a domain model such as SPECTER2 might give better
scientific similarity but costs ~5× more compute.

Lexical baselines: TF-IDF (uni+bigrams, min_df 5, max_df 0.5, 30k features,
sublinear tf) and LSA (100-d truncated SVD of TF-IDF).

## 4. Topic discovery

* **K-Means** on embeddings (cosine geometry via normalised vectors), `n_init=5`,
  seed 42. K-Means was chosen over HDBSCAN/BERTopic because every paper receives a topic
  (needed for complete time series) and it is fast and easy to explain.
* **Leakage guard:** the topic model is fitted **only on papers published ≤ 2021**
  (the start of the test period). Papers from 2022–2025 are assigned to the nearest
  existing centroid, mimicking what an analyst in 2021 could have done.
* **Choosing k:** a sweep over k ∈ {20, 30, 40, 60, 80} records silhouette (cosine),
  NPMI coherence, NMI with OpenAlex topics and minimum cluster size. k = 60 was chosen as
  a compromise between granularity (enough topics for the forecasting task) and cluster
  size (enough papers per topic-year to keep sampling noise manageable).
* **Comparison (H1):** embedding vs TF-IDF vs LSA clusterings at the same k, using
  NPMI coherence of top-10 keywords, keyword diversity, NMI/ARI with OpenAlex topic
  labels (an *independent reference*, not ground truth) and seed stability (mean
  pairwise ARI across three seeds).
* **Interpretation:** keywords from class-based TF-IDF (c-TF-IDF) with generic academic
  stop words removed; five representative papers closest to the centroid; dominant
  OpenAlex topics; per-topic NPMI; per-topic seed stability (best-match Jaccard overlap
  with two re-fits). **Labels are the top-3 keywords, generated automatically — no
  manual relabelling.**

## 5. Temporal analysis

Granularity is **calendar year** (many OpenAlex dates are only year-precise: a large
share of `publication_date` values fall on 1 January). For every topic *i* and year *t*:

| Feature | Definition (uses years ≤ t only) |
|---|---|
| `log_count` | ln(count + 0.5) |
| `log_share` | ln(share + 0.5/total), share = count / all sampled papers in *t* |
| `growth_1`, `growth_2` | ln-count change over 1 and 2 years |
| `share_growth_1`, `share_growth_2` | ln-share change over 1 and 2 years |
| `share_growth_mean3` | mean of the last 3 one-year share growths |
| `acceleration` | share_growth_1(t) − share_growth_1(t−1) |
| `volatility3` | std of the last 3 one-year share growths |
| `recent_vs_hist` | ln(share_t / mean share of all earlier years) |
| `log_cum_count` | ln(1 + cumulative count) |
| `topic_age` | years since the topic first had ≥ 5 papers (left-censored at 2013) |
| `novelty` *(semantic)* | 1 − cos(mean embedding of the topic's year-*t* papers, mean of all its earlier papers) |
| `cohesion` *(semantic)* | norm of the mean of unit embeddings of year-*t* papers (1 = all identical) |
| `oa_diversity` *(semantic/category)* | normalised entropy of OpenAlex topic labels among year-*t* papers |
| `neighbor_share_growth` *(semantic)* | mean share_growth_1 of the 5 semantically nearest topics (centroid cosine) |

Shares are used alongside counts because the whole field grew ~5× in 2013–2025; share
growth isolates topic-specific momentum.

**Trajectory classes (H2)** are rule-based on least-squares slopes of ln-share in
2013–2018 and 2021–2025 (threshold ±0.05 per year): sustained growth, recent growth,
rise then decline, declining, stable.

## 6. Emergence Score

For reference year *T* and window *W* = 3:

| Component | Weight | Definition |
|---|---|---|
| recent_growth | 0.35 | (ln s_T − ln s_{T−W}) / W |
| share_change | 0.30 | ln(mean share in window / mean share before window) |
| consistency | 0.20 | fraction of window years with positive share growth |
| recent_volume | 0.15 | ln(1 + papers in window) |

Each component is percentile-ranked across topics; the score is the weighted sum × 100.
Weights are configurable (`config.EMERGENCE_WEIGHTS`) and were set *a priori* (growth
signals dominate, consistency penalises one-off spikes, volume penalises tiny noisy
topics) — they were **not** tuned on the test results. The score is back-tested as an
early-warning ranking in the forecasting experiment, as is each component on its own.

## 7. Forecasting experiment

* **Unit:** a (topic, origin year *t*) pair. 60 topics × origins 2015–2024.
* **Primary target:** `y = ln share(t+1) − ln share(t)` (next-year relative growth).
  **Sensitivity targets:** 2-year share growth, and 1-year raw-count growth.
* **Emerging (classification view):** a topic is "emerging" in origin year *t* if its
  realised *y* is in the top quartile of that year. Methods are scored by
  **Precision@K** (K = 15): overlap between their top-K predicted and the true top-K.
* **Rolling-origin evaluation (expanding window):** test origins 2021–2024. For test
  origin *t*, models are trained on all origins ≤ *t − h* (targets observed by *t*). No
  random splitting.
* **Baselines:** no-change (y = 0), momentum (last growth), 3-year trend, training mean;
  ranking-only baselines: current publication count and the Emergence Score.
* **Models:** Ridge (RidgeCV, standardised), Random Forest (300 trees, min leaf 5),
  HistGradientBoosting (depth 3, lr 0.05, 200 iterations). Fixed hyper-parameters — not
  tuned on test data. Median imputation for early-year missing features.
* **Feature sets (H4):** `temporal` (count-based only) vs `temporal+semantic`.
* **Metrics:** MAE, RMSE, R² (pooled); Spearman ρ and Precision@K per origin, averaged.
* **Uncertainty:** paired cluster bootstrap over topics (2,000 resamples) for MAE
  differences: ML vs best baseline, and temporal+semantic vs temporal for each model.

### Leakage prevention

1. Features are backward-looking shifts/rolling windows of the history (unit test
   `test_features_do_not_use_future_data` changes all future values and checks that past
   features are unchanged).
2. The topic model and topic neighbourhoods are fitted on ≤ 2021 papers, before every
   test origin.
3. Training rows for origin *t* only include targets observed by *t*.
4. Citation counts are **excluded** as features: they are measured at collection time
   (2026), so they contain future information and are biased toward older papers.
5. Hyper-parameters and score weights were fixed before looking at test results.

## 8. Explainability

Permutation importance (30 repeats, MAE scoring) computed on each test origin's rows for
each model, averaged across origins with the standard deviation reported; stability is the
mean Spearman correlation of importance rankings between test years. Standardised Ridge
coefficients are also reported. These describe model behaviour, **not causation**.

## 9. Error analysis

False positives / negatives of the best model's top-K, errors by topic size and
volatility quartile (vs the no-change baseline), drift of later papers away from the
frozen topic model, term-frequency trends (terminology change), and citation-age bias.
