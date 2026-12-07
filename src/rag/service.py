"""
FinSight — FilingService

The single entry point the RAG agent uses:

    index = FilingService(config).get("NVDA")      # FilingIndex
    index.retriever.search("what are the main risks?", k=4)

First request for a ticker:  EDGAR -> HTML -> parse -> section-aware chunks ->
embed -> FAISS, all cached on disk.  Later requests load the cache; after
`filing_ttl_days` EDGAR is asked whether a newer 10-K exists (a network failure
during that check falls back to the cached copy instead of failing).

Cache layout (config.filings_cache_dir):
    <TICKER>/manifest.json   what was indexed, with which settings
    <TICKER>/raw.html        the downloaded filing (reused if only chunking changes)
    <TICKER>/chunks.jsonl    chunks + metadata (also the BM25 corpus)
    <TICKER>/faiss/          dense vector index
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import FinSightConfig
from src.rag.chunker import PIPELINE_VERSION, chunk_filing
from src.rag.edgar import EdgarClient, FilingNotFound, FilingRef
from src.rag.parser import parse_filing_html
from src.rag.retriever import HybridRetriever, load_reranker


@dataclass
class FilingIndex:
    manifest:  dict
    docs:      List[Document]
    retriever: HybridRetriever

    @property
    def company(self) -> str:
        return self.manifest["company"]


class FilingService:
    def __init__(
        self,
        config:     FinSightConfig,
        edgar:      Optional[EdgarClient] = None,
        embeddings=None,
        reranker=None,
    ):
        self.config      = config
        self._edgar      = edgar
        self._embeddings = embeddings
        self._reranker   = reranker
        self._reranker_loaded = reranker is not None
        self._indexes: Dict[str, FilingIndex] = {}
        self._locks:   Dict[str, threading.Lock] = {}
        self._guard    = threading.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, ticker: str) -> FilingIndex:
        """Return a ready-to-search index for the ticker's latest 10-K."""
        ticker = ticker.upper().strip()
        with self._lock_for(ticker):
            if ticker in self._indexes:
                return self._indexes[ticker]
            index = self._load_or_build(ticker)
            self._indexes[ticker] = index
            return index

    # ── Lazy components ───────────────────────────────────────────────────────

    @property
    def edgar(self) -> EdgarClient:
        if self._edgar is None:
            self._edgar = EdgarClient(self.config.sec_user_agent,
                                      min_interval=self.config.sec_min_interval)
        return self._edgar

    @property
    def embeddings(self):
        if self._embeddings is None:
            from src.rag.embedder import SentenceTransformerEmbeddings
            print(f"  [Filings] Loading embedding model {self.config.embedding_model}...")
            self._embeddings = SentenceTransformerEmbeddings(self.config.embedding_model)
        return self._embeddings

    @property
    def reranker(self):
        if not self._reranker_loaded:
            self._reranker = load_reranker(self.config.reranker_model)
            self._reranker_loaded = True
        return self._reranker

    # ── Internals ─────────────────────────────────────────────────────────────

    def _lock_for(self, ticker: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(ticker, threading.Lock())

    def _dir(self, ticker: str) -> str:
        return os.path.join(self.config.filings_cache_dir, ticker)

    def _settings(self) -> dict:
        return {
            "embedding_model": self.config.embedding_model,
            "chunk_size":      self.config.chunk_size,
            "chunk_overlap":   self.config.chunk_overlap,
            "pipeline":        PIPELINE_VERSION,
        }

    def _load_or_build(self, ticker: str) -> FilingIndex:
        d = self._dir(ticker)
        manifest = self._read_manifest(d)

        if manifest and self._settings_match(manifest):
            if not self._is_stale(manifest):
                return self._load(d, manifest)
            # Stale: ask EDGAR whether there is a newer 10-K.
            try:
                latest = self.edgar.latest_10k(ticker)
            except Exception as e:
                print(f"  [Filings] Could not check EDGAR for updates ({type(e).__name__}); "
                      "using cached filing.")
                return self._load(d, manifest)
            if latest.accession == manifest["accession"]:
                manifest["fetched_at"] = _now()
                self._write_manifest(d, manifest)
                return self._load(d, manifest)
            return self._build(ticker, latest)

        # No cache, or it was built with different settings (model / chunking /
        # pipeline version). In the second case re-index the SAME filing; raw.html
        # is reused, so no re-download.
        ref = self._ref_from_manifest(manifest) if manifest else self.edgar.latest_10k(ticker)
        return self._build(ticker, ref)

    def _settings_match(self, manifest: dict) -> bool:
        return all(manifest.get(k) == v for k, v in self._settings().items())

    def _is_stale(self, manifest: dict) -> bool:
        fetched = datetime.fromisoformat(manifest["fetched_at"])
        return datetime.now(timezone.utc) - fetched > timedelta(days=self.config.filing_ttl_days)

    def _build(self, ticker: str, ref: FilingRef) -> FilingIndex:
        d = self._dir(ticker)
        os.makedirs(d, exist_ok=True)
        raw_path = os.path.join(d, "raw.html")

        html = None
        prev = self._read_manifest(d)
        if prev and prev.get("accession") == ref.accession and os.path.exists(raw_path):
            with open(raw_path, encoding="utf-8") as f:       # only chunking/model changed
                html = f.read()
        if html is None:
            print(f"  [Filings] Downloading {ref.company} 10-K FY{ref.fiscal_year} ({ref.accession})...")
            html = self.edgar.download(ref)
            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(html)

        parsed = parse_filing_html(html)
        docs = chunk_filing(parsed, ref, self.config.chunk_size, self.config.chunk_overlap)
        if not docs:
            raise FilingNotFound(f"Could not extract any text from the {ticker} 10-K.")
        print(f"  [Filings] {len(parsed.sections)} sections -> {len(docs)} chunks; embedding...")

        vectorstore = FAISS.from_documents(docs, self.embeddings)
        vectorstore.save_local(os.path.join(d, "faiss"))
        with open(os.path.join(d, "chunks.jsonl"), "w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps({"text": doc.page_content, "metadata": doc.metadata}) + "\n")

        manifest = {
            **self._settings(),
            "ticker": ticker, "cik": ref.cik, "company": ref.company,
            "accession": ref.accession, "form": ref.form,
            "filing_date": ref.filing_date, "report_date": ref.report_date,
            "primary_doc": ref.primary_doc, "url": ref.url,
            "sections": [s.item for s in parsed.sections],
            "n_chunks": len(docs), "fetched_at": _now(),
        }
        self._write_manifest(d, manifest)               # written last: marks a complete build
        return self._make_index(manifest, docs, vectorstore)

    def _load(self, d: str, manifest: dict) -> FilingIndex:
        docs = []
        with open(os.path.join(d, "chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                docs.append(Document(page_content=row["text"], metadata=row["metadata"]))
        vectorstore = FAISS.load_local(
            os.path.join(d, "faiss"), self.embeddings,
            allow_dangerous_deserialization=True,           # index written by this app
        )
        return self._make_index(manifest, docs, vectorstore)

    def _make_index(self, manifest: dict, docs: List[Document], vectorstore: FAISS) -> FilingIndex:
        cfg = self.config
        retriever = HybridRetriever(
            docs, vectorstore, reranker=self.reranker,
            dense_k=cfg.rag_dense_k, bm25_k=cfg.rag_bm25_k,
            rerank_candidates=cfg.rag_rerank_candidates,
        )
        return FilingIndex(manifest=manifest, docs=docs, retriever=retriever)

    @staticmethod
    def _ref_from_manifest(m: dict) -> FilingRef:
        return FilingRef(
            ticker=m["ticker"], cik=m["cik"], company=m["company"],
            accession=m["accession"], form=m["form"], filing_date=m["filing_date"],
            report_date=m["report_date"], primary_doc=m["primary_doc"],
        )

    @staticmethod
    def _read_manifest(d: str) -> Optional[dict]:
        path = os.path.join(d, "manifest.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_manifest(d: str, manifest: dict) -> None:
        tmp = os.path.join(d, "manifest.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, os.path.join(d, "manifest.json"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
