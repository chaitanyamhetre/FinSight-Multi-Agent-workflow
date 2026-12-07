"""
FinSight — hybrid retriever

    query ──┬─► dense (FAISS, BGE embeddings) ─┐
            └─► BM25 (exact terms, numbers)  ──┴─► Reciprocal Rank Fusion
                                                       │
                                        cross-encoder reranker (optional)
                                                       │
                                                  top-k chunks

Why hybrid: dense search finds paraphrases ("what could hurt the business" ->
risk factors), BM25 finds exact tokens (product names, "iPhone", "supply
chain", "$391,035"). Fusion keeps what either one is confident about; the
cross-encoder then reads query and passage TOGETHER to reorder the shortlist.

An optional `sections` filter (e.g. ["1A"]) restricts search to given 10-K
items; if that leaves nothing, the search silently widens to the whole filing.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "by", "with", "as", "at", "that", "this", "it", "its", "from", "has",
    "have", "had", "what", "which", "how", "does", "do", "about",
}
RRF_K = 60


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over several best-first lists of ids."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder         # heavy import, lazy
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, docs: Sequence[Document]) -> List[float]:
        return [float(s) for s in self.model.predict([(query, d.page_content) for d in docs])]


def load_reranker(model_name: Optional[str]) -> Optional[CrossEncoderReranker]:
    """Return a reranker, or None (with a printed warning) if it cannot be loaded."""
    if not model_name:
        return None
    try:
        return CrossEncoderReranker(model_name)
    except Exception as e:
        print(f"  [Retriever] Reranker '{model_name}' unavailable "
              f"({type(e).__name__}: {e}); continuing without reranking.")
        return None


class HybridRetriever:
    def __init__(
        self,
        docs:                Sequence[Document],
        vectorstore:         FAISS,
        reranker:            Optional[object] = None,
        dense_k:             int = 30,
        bm25_k:              int = 30,
        rerank_candidates:   int = 20,
    ):
        self.docs              = list(docs)
        self.by_id             = {d.metadata["chunk_id"]: d for d in self.docs}
        self.vs                = vectorstore
        self.reranker          = reranker
        self.dense_k           = dense_k
        self.bm25_k            = bm25_k
        self.rerank_candidates = rerank_candidates
        self.bm25              = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    # ── Public ────────────────────────────────────────────────────────────────

    def search(
        self,
        query:    str,
        k:        int = 4,
        sections: Optional[Iterable[str]] = None,
        mode:     str = "hybrid",       # "hybrid" | "dense" | "bm25"  (dense/bm25 exist for ablations)
        rerank:   bool = True,          # False disables the cross-encoder even if one is loaded
    ) -> List[Document]:
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unknown retrieval mode: {mode!r}")
        allowed = {s.upper() for s in sections} if sections else None
        fused = self._fuse(query, allowed, mode)
        if not fused and allowed:                       # filter too narrow: widen
            fused = self._fuse(query, None, mode)
        candidates = fused[: self.rerank_candidates]

        if rerank and self.reranker and candidates:
            scores = self.reranker.score(query, [d for d, _ in candidates])
            candidates = [
                (d, {**info, "rerank": s}) for (d, info), s in zip(candidates, scores)
            ]
            candidates.sort(key=lambda x: x[1]["rerank"], reverse=True)

        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "retrieval": info})
            for d, info in candidates[:k]
        ]

    # ── Internals ─────────────────────────────────────────────────────────────

    def _fuse(self, query: str, allowed: Optional[set],
              mode: str = "hybrid") -> list[tuple[Document, dict]]:
        dense_ids = self._dense(query, allowed) if mode in ("hybrid", "dense") else []
        bm25_ids  = self._bm25(query, allowed)  if mode in ("hybrid", "bm25") else []
        dense_rank = {cid: r for r, cid in enumerate(dense_ids, 1)}
        bm25_rank  = {cid: r for r, cid in enumerate(bm25_ids, 1)}
        out = []
        for cid, score in rrf_fuse([dense_ids, bm25_ids]):
            out.append((self.by_id[cid], {
                "rrf": round(score, 5),
                "dense_rank": dense_rank.get(cid),
                "bm25_rank":  bm25_rank.get(cid),
            }))
        return out

    def _dense(self, query: str, allowed: Optional[set]) -> list[str]:
        flt = (lambda m: str(m.get("item", "")).upper() in allowed) if allowed else None
        hits = self.vs.similarity_search_with_score(
            query, k=self.dense_k, filter=flt,
            fetch_k=len(self.docs) if allowed else self.dense_k,
        )
        return [d.metadata["chunk_id"] for d, _ in hits]

    def _bm25(self, query: str, allowed: Optional[set]) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if allowed and str(self.docs[i].metadata.get("item", "")).upper() not in allowed:
                continue
            out.append(self.docs[i].metadata["chunk_id"])
            if len(out) >= self.bm25_k:
                break
        return out
