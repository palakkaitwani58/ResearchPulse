import pandas as pd
import pytest

from src.preprocessing import clean, normalize_text, normalize_title_key, reconstruct_abstract

LONG = " ".join(["word"] * 40)


def _row(**kw):
    base = {"openalex_id": "W1", "doi": None, "title_raw": "A title", "abstract_raw": LONG,
            "publication_year": 2020, "publication_date": "2020-05-01", "type": "article",
            "cited_by_count": 3, "oa_topic": "X", "oa_topic_id": "T1", "oa_keywords": ""}
    base.update(kw)
    return base


def test_reconstruct_abstract_orders_words():
    inv = {"world": [1], "hello": [0], "again": [3], "hello,": [2]}
    assert reconstruct_abstract(inv) == "hello world hello, again"


def test_reconstruct_abstract_empty():
    assert reconstruct_abstract(None) == ""
    assert reconstruct_abstract({}) == ""


def test_normalize_text_strips_html_and_whitespace():
    assert normalize_text("  <i>Deep</i>&amp;  wide\n nets ") == "Deep & wide nets"
    assert normalize_text(None) == ""


def test_title_key_ignores_case_and_punctuation():
    assert normalize_title_key("Deep Learning: A Survey!") == normalize_title_key("deep learning a survey")


def test_clean_removes_missing_duplicates_and_short():
    df = pd.DataFrame([
        _row(openalex_id="W1"),
        _row(openalex_id="W1"),                                  # duplicate id
        _row(openalex_id="W2", title_raw=""),                   # missing title
        _row(openalex_id="W3", abstract_raw=""),                # missing abstract
        _row(openalex_id="W4", abstract_raw="too short"),       # short abstract
        _row(openalex_id="W5", title_raw="A TITLE!"),           # duplicate title
        _row(openalex_id="W6", title_raw="Other", publication_year=1990),  # out of window
        _row(openalex_id="W7", title_raw="Different", doi="10.1/x"),
        _row(openalex_id="W8", title_raw="Different again", doi="10.1/x"),  # duplicate doi
    ])
    out, log = clean(df)
    assert sorted(out["openalex_id"]) == ["W1", "W7"]
    assert log["missing_title"] == 1 and log["missing_abstract"] == 1
    assert log["duplicate_id"] == 1 and log["duplicate_doi"] == 1 and log["duplicate_title"] == 1
    assert log["abstract_too_short"] == 1 and log["outside_year_window"] == 1
    assert all(t.startswith(ti) for t, ti in zip(out["text"], out["title"]))


def test_clean_raises_on_nothing_left():
    df = pd.DataFrame([_row(title_raw="")])
    with pytest.raises(Exception):
        clean(df)
from src.preprocessing import normalize_text
def test_nan_is_empty():
    assert normalize_text(float("nan")) == "" and normalize_text("   ") == ""
