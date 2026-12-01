"""Topic discovery by clustering and the metrics used to compare methods.

Methods compared (H1):
* ``embedding``: K-Means on sentence embeddings (cosine geometry, since vectors
  are L2-normalised).
* ``tfidf``: K-Means on L2-normalised TF-IDF vectors (lexical/keyword baseline).
* ``lsa``: K-Means on 100-d LSA (truncated SVD of TF-IDF) - a common, stronger
  lexical baseline.

Quality is judged with criteria that do NOT favour any one representation:
* NPMI topic coherence of each cluster's top-10 c-TF-IDF words, computed from
  document co-occurrence in the corpus.
* Topic diversity: fraction of unique words among all clusters' top-10 words.
* Agreement (NMI / ARI) with OpenAlex's own topic labels, which come from an
  independent classifier and are used as a *reference*, not ground truth.
* Seed stability: ARI between K-Means runs with different random seeds.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def fit_kmeans(X, k: int, seed: int = config.RANDOM_SEED, fit_mask: np.ndarray | None = None):
    """Fit K-Means on rows in ``fit_mask`` (all rows if None); assign every row."""
    km = KMeans(n_clusters=k, n_init=5, random_state=seed)
    X_fit = X if fit_mask is None else X[fit_mask]
    km.fit(X_fit)
    return km, km.predict(X)


def npmi_coherence(top_words: list[list[str]], X_bin, vocab_index: dict[str, int],
                   eps: float = 1e-12) -> list[float]:
    """Average pairwise NPMI of each topic's top words (document co-occurrence).

    ``X_bin`` is a (docs x vocab) binary sparse matrix and ``vocab_index`` maps a
    term to its column. NPMI(w1,w2) = log(p12/(p1 p2)) / -log(p12) lies in
    [-1, 1]; higher means the words tend to appear in the same documents.
    Words missing from the vocabulary are ignored.
    """
    used = sorted({w for ws in top_words for w in ws if w in vocab_index})
    index = {w: i for i, w in enumerate(used)}
    sub = X_bin[:, [vocab_index[w] for w in used]].astype(np.float64)
    n_docs = X_bin.shape[0]
    p = np.asarray(sub.mean(axis=0)).ravel()
    p_joint = np.asarray((sub.T @ sub).todense()) / n_docs
    scores = []
    for words in top_words:
        vals = []
        for a, b in itertools.combinations([index[w] for w in words if w in index], 2):
            pj = p_joint[a, b]
            if pj <= 0:
                vals.append(-1.0)
                continue
            vals.append(np.log(pj / (p[a] * p[b] + eps)) / (-np.log(pj) + eps))
        scores.append(float(np.mean(vals)) if vals else 0.0)
    return scores


def topic_diversity(top_words: list[list[str]]) -> float:
    """Fraction of unique words across all topics' top-word lists."""
    flat = [w for ws in top_words for w in ws]
    return len(set(flat)) / max(1, len(flat))


def reference_agreement(labels: np.ndarray, reference: np.ndarray) -> dict:
    """NMI/ARI between cluster labels and an external reference labelling."""
    mask = np.array([r is not None and r == r for r in reference])  # drop None/NaN
    return {
        "nmi_vs_openalex": float(normalized_mutual_info_score(reference[mask], labels[mask])),
        "ari_vs_openalex": float(adjusted_rand_score(reference[mask], labels[mask])),
    }


def seed_stability(X, k: int, seeds=(1, 2, 3), fit_mask=None, sample: int = 15_000) -> float:
    """Mean pairwise ARI between K-Means solutions with different seeds."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    n = X.shape[0]
    idx = rng.choice(n, size=min(sample, n), replace=False)
    sub_mask = None if fit_mask is None else fit_mask[idx]
    runs = [fit_kmeans(X[idx], k, seed=s, fit_mask=sub_mask)[1] for s in seeds]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2)]))


def embedding_silhouette(emb: np.ndarray, labels: np.ndarray, sample: int = 8_000) -> float:
    """Cosine silhouette in embedding space on a random subsample."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.choice(len(labels), size=min(sample, len(labels)), replace=False)
    return float(silhouette_score(emb[idx], labels[idx], metric="cosine"))
