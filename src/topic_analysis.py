"""Interpreting clusters: keywords, representative papers, labels.

Keywords use class-based TF-IDF (c-TF-IDF, as popularised by BERTopic): all
documents in a cluster are treated as one large document, and a word scores
highly if it is frequent in that cluster but rare across clusters.

Topic labels are generated *automatically* from the top three keywords; no
manual relabelling is applied (see docs/methodology.md).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Generic academic words that otherwise dominate every topic's keyword list.
DOMAIN_STOP_WORDS = {
    "paper", "propose", "proposed", "method", "methods", "approach", "approaches", "results",
    "result", "based", "using", "used", "use", "study", "show", "shows", "present", "new",
    "novel", "model", "models", "performance", "problem", "problems", "data", "different",
    "work", "existing", "experiments", "experimental", "demonstrate", "algorithm",
    "algorithms", "achieve", "achieves", "furthermore", "addition", "also", "art", "state",
    "propose", "framework", "task", "tasks", "provide", "provides", "however", "significantly",
    "effectiveness", "effective", "compared", "high", "improve", "improved", "techniques",
    "technique", "accuracy", "dataset", "datasets", "learning", "including", "analysis",
    "systems", "research", "important", "various", "application", "applications", "time",
    "article", "methodology", "introduce", "introduces", "outperforms", "superior",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | DOMAIN_STOP_WORDS)


def ctfidf_keywords(texts: list[str], labels: np.ndarray, n_words: int = config.N_KEYWORDS
                    ) -> dict[int, list[str]]:
    """Top c-TF-IDF words (unigrams + bigrams) for every cluster label."""
    labels = np.asarray(labels)
    topics = np.unique(labels)
    joined = [" ".join(t for t, l in zip(texts, labels) if l == k) for k in topics]
    vec = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b", max_features=50_000)
    tf = vec.fit_transform(joined).astype(np.float64)
    tf = tf.multiply(1.0 / np.maximum(tf.sum(axis=1), 1)).tocsr()
    freq = np.asarray(tf.sum(axis=0)).ravel()
    idf = np.log(1 + (tf.shape[0] * tf.mean()) / np.maximum(freq, 1e-12))
    scores = tf.multiply(idf).tocsr()
    vocab = np.array(vec.get_feature_names_out())
    out: dict[int, list[str]] = {}
    for row, k in enumerate(topics):
        r = scores.getrow(row).toarray().ravel()
        order = np.argsort(-r)
        words: list[str] = []
        for j in order:
            w = vocab[j]
            # skip a unigram already covered by a chosen bigram and vice versa
            if any(w in c.split() or c in w.split() for c in words):
                continue
            words.append(w)
            if len(words) == n_words:
                break
        out[int(k)] = words
    return out


def make_label(keywords: list[str], n: int = 3) -> str:
    """Automatic, transparent label from the first ``n`` keywords."""
    return " / ".join(keywords[:n])


def representative_papers(df: pd.DataFrame, emb: np.ndarray, labels: np.ndarray,
                          centroids: np.ndarray, n: int = config.N_REPRESENTATIVE
                          ) -> dict[int, list[dict]]:
    """Papers closest (cosine) to each cluster centroid."""
    cents = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    sims = np.einsum("ij,ij->i", emb, cents[labels])
    out: dict[int, list[dict]] = {}
    tmp = pd.DataFrame({"label": labels, "sim": sims, "i": np.arange(len(labels))})
    for k, g in tmp.groupby("label"):
        top = g.nlargest(n, "sim")
        out[int(k)] = [{"title": df.at[i, "title"], "year": int(df.at[i, "year"]),
                        "openalex_id": df.at[i, "openalex_id"], "similarity": round(float(s), 3)}
                       for i, s in zip(top["i"], top["sim"])]
    return out


def dominant_reference_topics(df: pd.DataFrame, labels: np.ndarray, n: int = 3
                              ) -> dict[int, list[tuple[str, float]]]:
    """Most common OpenAlex topic labels within each cluster (share of papers)."""
    out = {}
    tmp = pd.DataFrame({"label": labels, "oa": df["oa_topic"].values})
    for k, g in tmp.groupby("label"):
        vc = g["oa"].value_counts(normalize=True).head(n)
        out[int(k)] = [(str(t), round(float(s), 3)) for t, s in vc.items()]
    return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
