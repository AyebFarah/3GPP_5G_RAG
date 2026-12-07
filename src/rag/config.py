"""Shared settings: paths, corpus metadata and pipeline parameters."""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Data"
ARTIFACTS_DIR = ROOT / "artifacts"
PARSED_DIR = ARTIFACTS_DIR / "parsed"
CHUNKS_DIR = ARTIFACTS_DIR / "chunks"
INDEX_DIR = ARTIFACTS_DIR / "index"
FIXTURES_DIR = ROOT / "tests" / "fixtures"

# --- Corpus ------------------------------------------------------------------
RELEASE = "Rel-18"

SPECS = {
    "TS 23.501": {"zip": "23501-ic0.zip", "version": "18.12.0",
                  "out": "ts_23501.json", "skip_annex": "Annex R"},
    "TS 24.501": {"zip": "24501-ie0.zip", "version": "18.14.0",
                  "out": "ts_24501.json", "skip_annex": "Annex F"},
}
PARSED_FILES = [PARSED_DIR / meta["out"] for meta in SPECS.values()]

# --- Chunking ------------------------------------------------------------------
CHUNKS_FILE = CHUNKS_DIR / "chunks.jsonl"
CHUNK_MAX_WORDS = 350      # max words per chunk, header line included
CHUNK_OVERLAP_WORDS = 50   # words repeated from the previous text chunk
MIN_SECTION_WORDS = 5      # sections with less own content give no chunk

# --- Indexing ------------------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_BATCH_SIZE = 32
# Query prefix expected by bge v1.5 models.
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHROMA_DIR = INDEX_DIR / "chroma"
CHROMA_COLLECTION = "spec_chunks"
BM25_FILE = INDEX_DIR / "bm25.pkl"
INDEX_MANIFEST = INDEX_DIR / "manifest.json"
BM25_K1 = 1.5
BM25_B = 0.75

# --- Retrieval -----------------------------------------------------------------
IDENTIFIER_POOL = 20         # reranker slots reserved for chunks containing a rare identifier of the question (0 = off)
IDENTIFIER_MAX_CHUNKS = 40   # identifier found in more chunks than this (5GMM, N11...) is too common to help
TOP_K = 5                  # chunks returned by retrieve()
CANDIDATES = 100
RERANK_CANDIDATES = 60
RRF_K = 60                 # Reciprocal Rank Fusion constant
MAX_PER_SECTION = 2        # max chunks of one section in the final top-k
TABLE_KEYED = True
ROUTING_MODE = "soft"      # "soft": boost the routed spec, "hard": search only the routed spec

# --- Reranking -----------------------------------------------------------------
RERANKER_MODEL = "BAAI/bge-reranker-base"   # light alternative: "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_MAX_LENGTH = 512
RERANKER_BATCH_SIZE = 16

# --- Generation ----------------------------------------------------------------
CITATION_REMINDER = True   # append a short answer-format reminder to the user message
CITATION_RETRY = True      # one retry if the first answer has no valid citation tag
LLM_PROVIDER = "ollama"
LLM_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024
OLLAMA_NUM_CTX = 8192
REFUSAL = "I could not find this information in the documents."

# --- Evaluation ----------------------------------------------------------------
TESTSET_FILE = ROOT / "eval" / "testset.json"
RESULTS_DIR = ROOT / "results"
EVAL_KS = (1, 3, 5, 10)
