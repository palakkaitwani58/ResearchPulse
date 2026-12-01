### Data and sampling
* **5 % random sample.** Topic-year counts are small (median 39 papers; 5.6 % of topic-years have < 10). An estimated ~61 % of the variance of next-year share growth is Poisson sampling noise, which caps achievable accuracy (estimated MAE floor ≈ 0.148 vs best model 0.177) and lets models profit from mean reversion of noise. The split-half control quantifies this; a larger sample (or the full population) would reduce it.
* **Source bias.** OpenAlex coverage, abstract availability (publisher-dependent) and its own topic classifier define the population. "AI" here means OpenAlex subfield 1702, which includes many applied and regional-journal papers and under-represents work classified under other subfields (e.g. computer vision is largely in a different subfield). Only English papers were used.
* **Indexing lag and re-classification.** The 2025 counts were collected in December 2026 and may still grow; OpenAlex re-classifies works over time, so a re-collection will differ slightly.
* **Dates.** ~18 % of records have a 1 January publication date (often year-only precision), so yearly granularity was used; this gives only 13 time points.

### Method
* **Frozen topic model.** Fitting topics on ≤ 2021 papers prevents leakage but means post-2021 directions (LLMs, diffusion models) have no topic of their own. The share of papers far from any centroid rises from 3.8 % (2021) to 5.4 % (2025). A rolling re-fit with topic matching would address this.
* **Cluster instability.** K-Means solutions differ across seeds (mean ARI 0.62; per-topic best-match Jaccard ranges from 0.11 to 0.97). Topics with low stability (e.g. NER, POMDP/planning, SAT/ASP) should be interpreted cautiously.
* **Automatic labels** are the top-3 c-TF-IDF keywords; they can be cryptic (e.g. "humanity / ai technologies / inventions" ≈ essays on AI and society). Keywords are computed on all assigned papers (2013–2025) for description only and are not used by the models.
* **Short series, few test years.** Four test origins (2021–2024) and 60 topics give 240 test rows per experiment; results (especially feature importance, whose ranking correlation across test years is only 0.26–0.32) are noisy.
* **Heuristic score.** Emergence Score weights were set a priori and are not optimised; different weights change the ranking (see notebook 03).

### Interpretation
* **Publication counts ≠ importance.** A topic can grow because of hype, special issues, or low-cost applied papers; influential ideas can have few papers.
* **Citations were excluded** from features: they are measured at collection time (median 5 citations for 2013 papers vs 2 for 2025), so they leak future information and are age-biased.
* **Terminology drift.** "Neural network" mentions fall after 2019 while "deep learning", "transformer" and "LLM" rise; lexical methods are especially sensitive to this, and embeddings only partly absorb it.
* **Feature importance is not causal** and is unstable with correlated features.
* This is a course-scale exploratory study, not peer-reviewed research, and no claim of novelty is made.
