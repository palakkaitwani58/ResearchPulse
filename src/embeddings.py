"""Semantic representations of papers.

We embed ``title + ". " + abstract`` with a pretrained Sentence-Transformers
model (default: all-MiniLM-L6-v2, 384-d). It is small enough to run on a CPU in
minutes for tens of thousands of documents while giving strong general-purpose
semantic similarity. Inputs longer than the model's limit (256 word pieces) are
truncated, so mostly the title and first part of the abstract are used.

A TF-IDF representation is also provided as the lexical (keyword) baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def embed_texts(texts: list[str], model_name: str = config.EMBEDDING_MODEL,
                batch_size: int = config.EMBED_BATCH_SIZE) -> np.ndarray:
    """Return L2-normalised sentence embeddings (n_docs x dim, float32)."""
    from sentence_transformers import SentenceTransformer  # heavy import kept local
    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def load_or_compute_embeddings(texts: list[str], ids: list[str],
                               path: Path = config.EMBEDDINGS_FILE, force: bool = False) -> np.ndarray:
    """Embeddings aligned to ``ids``, cached on disk and keyed by paper ID.

    Only papers missing from the cache are embedded, so small changes to the
    cleaning rules do not force a full recomputation.
    """
    id_path = path.with_name(path.stem + "_ids.npy")
    cache: dict[str, np.ndarray] = {}
    if path.exists() and id_path.exists() and not force:
        old = np.load(path)
        cache = dict(zip(np.load(id_path, allow_pickle=True).tolist(), old))
    todo = [i for i, pid in enumerate(ids) if pid not in cache]
    if todo:
        new = embed_texts([texts[i] for i in todo])
        cache.update({ids[i]: v for i, v in zip(todo, new)})
    emb = np.stack([cache[pid] for pid in ids]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    np.save(id_path, np.array(ids, dtype=object), allow_pickle=True)
    return emb


def tfidf_matrix(texts: list[str], fit_mask: np.ndarray | None = None):
    """TF-IDF baseline representation (fitted on ``fit_mask`` rows only)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.5,
                          ngram_range=(1, 2), max_features=30_000, sublinear_tf=True)
    texts = list(texts)
    if fit_mask is None:
        X = vec.fit_transform(texts)
    else:
        vec.fit([t for t, m in zip(texts, fit_mask) if m])
        X = vec.transform(texts)
    return X, vec
