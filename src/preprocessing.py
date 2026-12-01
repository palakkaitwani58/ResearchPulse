"""Cleaning and validation of raw OpenAlex records.

Steps (each is logged with the number of records affected):
1. Reconstruct abstracts from OpenAlex's inverted index.
2. Drop records with missing / empty titles or abstracts.
3. Parse publication dates; drop records outside the study window.
4. Remove invalid abstracts (too short/long, boilerplate such as
   "abstract not available") - done before de-duplication so that a valid
   copy of a paper is never dropped in favour of an invalid one.
5. Remove duplicates (same OpenAlex ID, same DOI, or same normalised title).
6. Normalise whitespace / HTML while keeping the original text.

Usage::

    python -m src.preprocessing
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

BOILERPLATE_PATTERNS = re.compile(
    r"(?:abstract not available|no abstract|this article has been retracted|"
    r"^\s*abstract\s*$|copyright ©|all rights reserved\.?$)",
    flags=re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def reconstruct_abstract(inverted_index: dict | None) -> str:
    """Rebuild abstract text from OpenAlex's ``abstract_inverted_index``.

    OpenAlex stores abstracts as ``{word: [positions]}``. We place every word at
    each of its positions and join them back together.
    """
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    return " ".join(positions[i] for i in sorted(positions))


def normalize_text(text: str | None) -> str:
    """Unescape HTML entities, strip tags and collapse whitespace."""
    if text is None or (isinstance(text, float) and text != text) or not str(text).strip():
        return ""  # None, NaN or blank
    text = html.unescape(str(text))
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def normalize_title_key(title: str) -> str:
    """Aggressive normalisation used only for duplicate detection."""
    return re.sub(r"[^a-z0-9]", "", title.lower())


def flatten_record(rec: dict) -> dict:
    """Extract the fields we use from one raw OpenAlex work."""
    pt = rec.get("primary_topic") or {}
    return {
        "openalex_id": (rec.get("id") or "").replace("https://openalex.org/", ""),
        "doi": rec.get("doi"),
        "title_raw": rec.get("title"),
        "abstract_raw": reconstruct_abstract(rec.get("abstract_inverted_index")),
        "publication_year": rec.get("publication_year"),
        "publication_date": rec.get("publication_date"),
        "type": rec.get("type"),
        "cited_by_count": rec.get("cited_by_count"),
        "oa_topic": pt.get("display_name"),
        "oa_topic_id": (pt.get("id") or "").replace("https://openalex.org/", ""),
        "oa_keywords": "; ".join(k.get("display_name", "") for k in (rec.get("keywords") or [])),
    }


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Load raw JSONL into a flat DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data_collection` first.")
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(flatten_record(json.loads(line)))
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply all cleaning steps. Returns the clean frame and a step log."""
    log: dict[str, int] = {"raw_records": len(df)}
    df = df.copy()

    df["title"] = df["title_raw"].map(normalize_text)
    df["abstract"] = df["abstract_raw"].map(normalize_text)
    log["missing_title"] = int((df["title"] == "").sum())
    log["missing_abstract"] = int((df["abstract"] == "").sum())
    df = df[(df["title"] != "") & (df["abstract"] != "")]

    # dates: prefer full date, fall back to year
    df["publication_date"] = pd.to_datetime(df["publication_date"], errors="coerce")
    df["year"] = pd.to_numeric(df["publication_year"], errors="coerce")
    log["unparseable_year"] = int(df["year"].isna().sum())
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    in_window = df["year"].between(config.START_YEAR, config.END_YEAR)
    log["outside_year_window"] = int((~in_window).sum())
    df = df[in_window]

    # invalid abstracts
    df["abstract_words"] = df["abstract"].str.split().str.len()
    df["title_words"] = df["title"].str.split().str.len()
    boiler = df["abstract"].str.contains(BOILERPLATE_PATTERNS) & (df["abstract_words"] < 60)
    log["boilerplate_abstract"] = int(boiler.sum())
    df = df[~boiler]
    too_short = df["abstract_words"] < config.MIN_ABSTRACT_WORDS
    too_long = df["abstract_words"] > config.MAX_ABSTRACT_WORDS
    log["abstract_too_short"] = int(too_short.sum())
    log["abstract_too_long"] = int(too_long.sum())
    df = df[~too_short & ~too_long]

    # duplicates
    n0 = len(df)
    df = df.drop_duplicates(subset="openalex_id")
    log["duplicate_id"] = n0 - len(df)
    n0 = len(df)
    has_doi = df["doi"].notna()
    df = pd.concat([df[has_doi].drop_duplicates(subset="doi"), df[~has_doi]])
    log["duplicate_doi"] = n0 - len(df)
    n0 = len(df)
    df["_tkey"] = df["title"].map(normalize_title_key)
    df = df.drop_duplicates(subset="_tkey").drop(columns="_tkey")
    log["duplicate_title"] = n0 - len(df)

    df["text"] = df["title"] + ". " + df["abstract"]
    df["cited_by_count"] = pd.to_numeric(df["cited_by_count"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values(["year", "openalex_id"]).reset_index(drop=True)
    log["clean_records"] = len(df)
    validate(df)
    return df, log


def validate(df: pd.DataFrame) -> None:
    """Basic schema/content assertions on the cleaned dataset."""
    if df.empty:
        raise ValueError("No records left after cleaning")
    required = ["openalex_id", "title", "abstract", "year", "text"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df["openalex_id"].duplicated().any():
        raise ValueError("Duplicate IDs after cleaning")
    if (df["title"] == "").any() or (df["abstract"] == "").any():
        raise ValueError("Empty text after cleaning")
    if not df["year"].between(config.START_YEAR, config.END_YEAR).all():
        raise ValueError("Year outside study window")


def main() -> None:
    raw = load_raw()
    clean_df, log = clean(raw)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["openalex_id", "doi", "title", "abstract", "text", "year", "publication_date",
            "type", "cited_by_count", "oa_topic", "oa_topic_id", "oa_keywords",
            "abstract_words", "title_words"]
    clean_df[keep].to_parquet(config.CLEAN_FILE, index=False)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLE_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    for k, v in log.items():
        print(f"{k:>22}: {v:,}")


if __name__ == "__main__":
    main()
