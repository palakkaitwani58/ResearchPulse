"""Central configuration for ResearchPulse.

All tunable choices (data filters, model settings, scoring weights, evaluation
splits) live here so that experiments are reproducible and easy to modify.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

RAW_FILE = RAW_DIR / "openalex_ai_works.jsonl"
COLLECTION_LOG = RAW_DIR / "collection_log.json"
CLEAN_FILE = PROCESSED_DIR / "papers_clean.parquet"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
ASSIGNMENTS_FILE = PROCESSED_DIR / "paper_topics.parquet"

RANDOM_SEED = 42

# ---------------------------------------------------------------- data collection
OPENALEX_URL = "https://api.openalex.org/works"
# OpenAlex subfield 1702 = "Artificial Intelligence" (Computer Science field).
OPENALEX_FILTERS = {
    "primary_topic.subfield.id": "1702",
    "has_abstract": "true",
    "language": "en",
    "type": "article|preprint|conference-paper",
}
START_YEAR = 2013
END_YEAR = 2025            # last *complete* calendar year at collection time
SAMPLE_FRACTION = 0.05     # same fraction for every year -> unbiased volume trends
MAX_PER_YEAR = 10_000      # OpenAlex `sample` limit
PER_PAGE = 200
REQUEST_PAUSE_S = 0.15     # stay well below OpenAlex's 10 req/s limit
SELECT_FIELDS = (
    "id,doi,title,publication_year,publication_date,type,language,"
    "abstract_inverted_index,cited_by_count,primary_topic,topics,keywords"
)

# ---------------------------------------------------------------- preprocessing
MIN_ABSTRACT_WORDS = 30
MAX_ABSTRACT_WORDS = 1000

# ---------------------------------------------------------------- embeddings / clustering
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64
N_TOPICS = 60                       # chosen via silhouette/coherence sweep (see results)
K_SWEEP = [20, 30, 40, 60, 80]
TOPIC_FIT_END_YEAR = 2021           # topic model is fitted ONLY on papers <= this year
N_KEYWORDS = 10
N_REPRESENTATIVE = 5

# ---------------------------------------------------------------- temporal analysis / emergence
RECENT_WINDOW = 3                   # years treated as "recent" for emergence scoring
EMERGENCE_WEIGHTS = {               # documented in docs/methodology.md
    "recent_growth": 0.35,          # CAGR over the recent window
    "share_change": 0.30,           # change in share of all papers (recent vs. historical)
    "consistency": 0.20,            # fraction of recent years with positive growth
    "recent_volume": 0.15,          # log volume in recent window (guards against tiny topics)
}

# ---------------------------------------------------------------- forecasting
HORIZON = 1                         # predict growth from year t to t+HORIZON
MIN_HISTORY = 3                     # need >= this many years of history for features
TRAIN_ORIGINS = list(range(2016, TOPIC_FIT_END_YEAR))          # targets up to 2021
TEST_ORIGINS = list(range(TOPIC_FIT_END_YEAR, END_YEAR))       # 2021..2024 -> targets 2022..2025
EMERGING_QUANTILE = 0.75            # "emerging" = top-quartile growth within an origin year
