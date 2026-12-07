"""
FinSight — Central configuration
All API keys, model names, paths, and constants live here.
"""
import os
from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Optional

load_dotenv()

@dataclass
class FinSightConfig:
    # ── LLM ───────────────────────────────────────────────────────────────────
    groq_api_key: Optional[str]  = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float       = 0.0

    # ── SEC EDGAR (filings are fetched on demand, nothing is pre-indexed) ────
    # SEC requires a descriptive User-Agent with contact info, e.g.
    #   "Jane Doe jane@example.com"   (env: SEC_USER_AGENT)
    sec_user_agent:   str   = ""
    sec_min_interval: float = 0.15           # seconds between requests (SEC limit: 10/s)
    filings_cache_dir: str  = "./.finsight_cache"
    filing_ttl_days:  int   = 30             # re-check EDGAR for a newer 10-K after this

    # ── Embeddings / reranker ────────────────────────────────────────────────
    embedding_model: str            = "BAAI/bge-base-en-v1.5"
    reranker_model:  Optional[str]  = "BAAI/bge-reranker-base"   # None disables reranking

    # ── Chunking (section-aware) ─────────────────────────────────────────────
    chunk_size:    int = 1000
    chunk_overlap: int = 150

    # ── RAG retrieval ────────────────────────────────────────────────────────
    rag_dense_k:            int = 30   # candidates from vector search
    rag_bm25_k:             int = 30   # candidates from BM25
    rag_rerank_candidates:  int = 20   # fused candidates passed to the reranker
    rag_per_query_k:        int = 3    # chunks kept per memo topic
    rag_question_k:         int = 6    # chunks kept for a free-form question
    rag_search_mode:        str = "hybrid"   # "hybrid" | "dense" | "bm25" (ablations)
    rag_use_reranker:       bool = True      # False = skip the cross-encoder

    # ── Agentic workflow ─────────────────────────────────────────────────────
    max_revisions:         int = 2     # critic -> writer loops before giving up
    critic_max_ungrounded: int = 3     # numbers in the memo not found in sources
    fetch_retries:         int = 2     # extra attempts for flaky data sources
    fetch_backoff_s:     float = 1.5   # sleep = backoff * attempt

    # ── News search ──────────────────────────────────────────────────────────
    news_query_year: str = ""          # "" = use the current year
    news_snippet_chars: int = 500

    # ── Supported companies (for RAG filter + display names) ─────────────────
    company_map: dict = field(default_factory=lambda: {
        "AAPL":  "Apple",
        "TSLA":  "Tesla",
        "MSFT":  "Microsoft",
        "GOOGL": "Google",
        "AMZN":  "Amazon",
        "NVDA":  "NVIDIA",
        "META":  "Meta",
    })

    # None = any US-listed 10-K filer (fetched from EDGAR). Set a list to restrict.
    rag_supported_tickers: Optional[list] = None

    def apply_env(self) -> "FinSightConfig":
        """Pull GROQ_API_KEY / SEC_USER_AGENT from the environment if not set."""
        if not self.groq_api_key:
            self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        if not self.sec_user_agent:
            self.sec_user_agent = os.getenv("SEC_USER_AGENT", "")
        return self

    def set_groq_env(self):
        """Write the key into os.environ so LangChain picks it up."""
        if self.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.groq_api_key
