# Data

| Folder | Contents | In git? |
|---|---|---|
| `raw/openalex_ai_works.jsonl` | Raw OpenAlex work records (one JSON per line, ~200 MB) | No – regenerate |
| `raw/collection_log.json` | Access date, filters, population and sample size per year | Yes |
| `processed/` | Cleaned papers, embeddings, topic assignments | No – regenerate |

**Source.** [OpenAlex](https://openalex.org) works API (`https://api.openalex.org/works`).
OpenAlex data is released under the **CC0** public-domain dedication; no API key is
needed (set `OPENALEX_EMAIL` to join the polite pool).

**Query.** `primary_topic.subfield.id:1702` (Artificial Intelligence), `has_abstract:true`,
`language:en`, `type:article|preprint|conference-paper`, `publication_year` 2013–2025.

**Sampling.** For every year a seeded random sample (`sample=N&seed=42+year`) of
5 % of the matching works is drawn (see `collection_log.json` for exact numbers).
The same fraction in every year keeps topic shares unbiased.

**Recreate.**
```bash
python -m src.data_collection   # ~5 min, ~210 API calls
python run_pipeline.py          # cleaning, embeddings, topics, experiments
```
Because OpenAlex is continuously updated (new works, re-classification), a later
re-collection will not be byte-identical; the logged access date documents the
snapshot used for the reported results.
