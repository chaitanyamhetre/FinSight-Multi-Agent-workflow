"""
FinSight — embedding model wrapper

Uses sentence-transformers directly (instead of langchain's generic wrapper) so
BGE-style models get their recommended QUERY instruction prefix, which
noticeably helps retrieval. Embeddings are L2-normalised, so FAISS L2 ranking is
equivalent to cosine ranking.
"""

from __future__ import annotations

from typing import List

from langchain_core.embeddings import Embeddings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_query_prefix(model_name: str) -> str:
    name = model_name.lower()
    return BGE_QUERY_PREFIX if "bge" in name and "-en" in name else ""


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str, query_prefix: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer   # heavy import, lazy
        self.model_name   = model_name
        self.query_prefix = default_query_prefix(model_name) if query_prefix is None else query_prefix
        self.batch_size   = batch_size
        self.model        = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self.model.encode(self.query_prefix + text, normalize_embeddings=True)
        return vec.tolist()
