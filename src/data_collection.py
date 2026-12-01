"""Reproducible collection of paper metadata from the OpenAlex API.

Design
------
For every publication year we first ask OpenAlex how many works match the
filters, then draw a *seeded random sample* of ``SAMPLE_FRACTION`` of them.
Using the same fraction for every year means that topic counts in our sample
are unbiased (scaled) estimates of true topic volume, so growth trends are not
distorted by the sampling design.

OpenAlex metadata is released under CC0. No API key is required; an optional
contact e-mail can be set via the ``OPENALEX_EMAIL`` environment variable to
join OpenAlex's "polite pool".

Usage::

    python -m src.data_collection
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def build_filter(year: int) -> str:
    """Return the OpenAlex ``filter`` string for one publication year."""
    parts = [f"{k}:{v}" for k, v in config.OPENALEX_FILTERS.items()]
    parts.append(f"publication_year:{year}")
    return ",".join(parts)


def _get(params: dict, retries: int = 5) -> dict:
    """GET the OpenAlex works endpoint with exponential back-off."""
    email = os.environ.get("OPENALEX_EMAIL")
    if email:
        params = {**params, "mailto": email}
    for attempt in range(retries):
        try:
            r = requests.get(config.OPENALEX_URL, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        except requests.RequestException as exc:  # network hiccup
            if attempt == retries - 1:
                raise RuntimeError(f"OpenAlex request failed: {exc}") from exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenAlex request failed after {retries} retries: {params}")


def count_works(year: int) -> int:
    """Number of works matching the filters in ``year``."""
    data = _get({"filter": build_filter(year), "per_page": 1, "select": "id"})
    return int(data["meta"]["count"])


def sample_year(year: int, n: int, seed: int) -> list[dict]:
    """Draw a seeded random sample of ``n`` works for ``year`` (paged)."""
    records: list[dict] = []
    pages = -(-n // config.PER_PAGE)
    for page in range(1, pages + 1):
        data = _get({
            "filter": build_filter(year),
            "sample": n,
            "seed": seed,
            "per_page": config.PER_PAGE,
            "page": page,
            "select": config.SELECT_FIELDS,
        })
        records.extend(data.get("results", []))
        time.sleep(config.REQUEST_PAUSE_S)
    return records


def collect(out_file: Path = config.RAW_FILE, log_file: Path = config.COLLECTION_LOG) -> dict:
    """Collect the full stratified sample and write raw JSONL plus a log."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    log = {
        "source": "OpenAlex (https://openalex.org), metadata licensed CC0",
        "endpoint": config.OPENALEX_URL,
        "access_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filters": config.OPENALEX_FILTERS,
        "years": [config.START_YEAR, config.END_YEAR],
        "sample_fraction": config.SAMPLE_FRACTION,
        "per_year": {},
    }
    with out_file.open("w", encoding="utf-8") as fh:
        for year in range(config.START_YEAR, config.END_YEAR + 1):
            total = count_works(year)
            n = min(config.MAX_PER_YEAR, max(1, round(total * config.SAMPLE_FRACTION)))
            recs = sample_year(year, n, seed=config.RANDOM_SEED + year)
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log["per_year"][str(year)] = {"population": total, "requested": n, "retrieved": len(recs)}
            print(f"{year}: population={total:,} requested={n:,} retrieved={len(recs):,}", flush=True)
    log["total_retrieved"] = sum(v["retrieved"] for v in log["per_year"].values())
    log_file.write_text(json.dumps(log, indent=2))
    return log


if __name__ == "__main__":
    summary = collect()
    print(f"Done: {summary['total_retrieved']:,} records -> {config.RAW_FILE}")
