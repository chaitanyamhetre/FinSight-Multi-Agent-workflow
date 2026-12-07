"""
FinSight — RAG Agent

Answers from the company's latest 10-K, fetched from SEC EDGAR on demand (any
ticker that files a 10-K), with every claim traceable to a section and page.

  summarise_with_sources()   multi-query retrieval for the investment memo:
                             one targeted query per topic (segments, performance,
                             cash flow, risks, strategy), each restricted to the
                             10-K items where that topic lives
  run_with_sources()         hybrid retrieval for a free-form question

Context chunks are labelled [S1], [S2], ... and the LLM must cite them inline.
The answer is returned with a SOURCES list (item, approx. page, filing URL).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_groq import ChatGroq

from src.config import FinSightConfig
from src.rag.edgar import FilingNotFound
from src.rag.service import FilingService


@dataclass(frozen=True)
class Topic:
    name:     str
    query:    str
    sections: Sequence[str]


MEMO_TOPICS: List[Topic] = [
    Topic("Business & revenue segments",
          "What products and services does the company sell, and how is revenue split "
          "by segment, product line or geography?", ["1", "7"]),
    Topic("Financial performance",
          "Year-over-year change in revenue, gross margin, operating income and net "
          "income, and what drove those changes", ["7"]),
    Topic("Cash flow & liquidity",
          "Operating cash flow, capital expenditures, share repurchases, dividends, "
          "debt and liquidity position", ["7", "8"]),
    Topic("Key risks",
          "The most significant risk factors facing the business", ["1A"]),
    Topic("Strategy, competition & outlook",
          "Company strategy, growth drivers, competitive position and management's outlook",
          ["1", "7"]),
]


_QA_PROMPT = """
You are a financial analyst. Answer the question using ONLY the numbered context
passages from the company's 10-K annual report.

Rules:
- Cite the passages you use inline, like [S1] or [S2][S4].
- If the context does not contain the answer, say so clearly. Do not guess.
- Quote figures exactly as they appear.

Context:
{context}

Question: {question}

Answer:
""".strip()

_SUMMARY_PROMPT = """
You are a financial analyst. Using ONLY the numbered 10-K passages below, write
findings for {company} ({ticker}), organised under exactly these headings:
{headings}

Rules:
- 2-5 concise bullets per heading.
- Cite the passages you use inline, like [S1] or [S2][S4].
- Quote figures exactly as they appear; do not compute new numbers.
- If a heading has no supporting passages, write "Not found in the retrieved 10-K text."

Context:
{context}
""".strip()


@dataclass
class RAGAnswer:
    ticker:    str
    text:      str
    sources:   List[dict] = field(default_factory=list)
    available: bool = True
    # Every passage the LLM was shown (not just the cited ones), for evaluation.
    contexts:  List[str] = field(default_factory=list)

    def formatted(self) -> str:
        """Answer plus a SOURCES block: the form the report writer consumes."""
        if not self.sources:
            return self.text
        lines = [
            f"{s['id']}: {s['company']} 10-K FY{s['fiscal_year']} (filed {s['filing_date']}), "
            f"{s['section']}{_page_suffix(s)} - {s['url']}"
            for s in self.sources
        ]
        return f"{self.text}\n\nSOURCES\n" + "\n".join(lines)


def _body(doc: Document) -> str:
    """Chunk text without its one-line context header."""
    return doc.page_content.split("\n", 1)[1] if "\n" in doc.page_content else doc.page_content


def _page_suffix(meta: dict) -> str:
    return f", ~p.{meta['page']}" if meta.get("page") else ""


def _section_label(meta: dict) -> str:
    return "Full document" if meta.get("item") == "FULL" else f"Item {meta['item']}: {meta['section_title']}"


def _cited_ids(text: str) -> set[int]:
    groups = re.findall(r"\[([^\]]*S\d+[^\]]*)\]", text)
    return {int(n) for g in groups for n in re.findall(r"S(\d+)", g)}


class RAGAgent:
    """Retrieves 10-K passages (hybrid search) and answers with citations."""

    def __init__(self, filings: FilingService, llm: ChatGroq, config: FinSightConfig):
        self.filings = filings
        self.llm     = llm
        self.config  = config

    # ── Public API ────────────────────────────────────────────────────────────

    def run_with_sources(self, ticker: str, question: str) -> RAGAnswer:
        ticker = ticker.upper()
        index, unavailable = self._index_or_unavailable(ticker)
        if unavailable:
            return unavailable

        print(f"  [RAGAgent] Hybrid retrieval for {ticker}: {question[:60]}...")
        docs = index.retriever.search(
            question, k=self.config.rag_question_k,
            mode=self.config.rag_search_mode, rerank=self.config.rag_use_reranker)
        labelled = self._label(docs)
        context  = "\n\n".join(f"[{sid}] ({_section_label(d.metadata)}{_page_suffix(d.metadata)})\n{_body(d)}"
                               for sid, d in labelled)
        text = self.llm.invoke(_QA_PROMPT.format(context=context, question=question)).content
        return RAGAnswer(ticker, text, self._sources(labelled, text),
                         contexts=[_body(d) for _, d in labelled])

    def summarise_with_sources(self, ticker: str) -> RAGAnswer:
        """Multi-query retrieval: one targeted search per memo topic."""
        ticker = ticker.upper()
        index, unavailable = self._index_or_unavailable(ticker)
        if unavailable:
            return unavailable

        print(f"  [RAGAgent] Multi-query retrieval for {ticker} ({len(MEMO_TOPICS)} topics)...")
        seen: Dict[str, str] = {}                  # chunk_id -> source id
        labelled: list[tuple[str, Document]] = []
        blocks: list[str] = []
        for topic in MEMO_TOPICS:
            hits = index.retriever.search(
                topic.query, k=self.config.rag_per_query_k, sections=topic.sections,
                mode=self.config.rag_search_mode, rerank=self.config.rag_use_reranker)
            parts = []
            for d in hits:
                cid = d.metadata["chunk_id"]
                if cid not in seen:                # a chunk can answer several topics
                    seen[cid] = f"S{len(seen) + 1}"
                    labelled.append((seen[cid], d))
                    parts.append(f"[{seen[cid]}] ({_section_label(d.metadata)}"
                                 f"{_page_suffix(d.metadata)})\n{_body(d)}")
                else:
                    parts.append(f"(see [{seen[cid]}] above)")
            blocks.append(f"### {topic.name}\n" + "\n\n".join(parts))

        prompt = _SUMMARY_PROMPT.format(
            company=index.company, ticker=ticker,
            headings="\n".join(f"- {t.name}" for t in MEMO_TOPICS),
            context="\n\n".join(blocks),
        )
        text = self.llm.invoke(prompt).content
        return RAGAnswer(ticker, text, self._sources(labelled, text),
                         contexts=[_body(d) for _, d in labelled])

    # Back-compat: plain strings (answer + SOURCES block)
    def run(self, ticker: str, question: str) -> str:
        return self.run_with_sources(ticker, question).formatted()

    def summarise(self, ticker: str) -> str:
        return self.summarise_with_sources(ticker).formatted()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _index_or_unavailable(self, ticker: str):
        allowed = self.config.rag_supported_tickers
        if allowed is not None and ticker not in allowed:
            return None, RAGAnswer(ticker, f"Annual-report search is restricted to: "
                                           f"{', '.join(allowed)}.", available=False)
        try:
            return self.filings.get(ticker), None
        except FilingNotFound as e:                # expected: no 10-K, not an error
            return None, RAGAnswer(ticker, f"No annual report (10-K) available for {ticker}: {e}",
                                   available=False)

    @staticmethod
    def _label(docs: Sequence[Document]) -> list[tuple[str, Document]]:
        return [(f"S{i}", d) for i, d in enumerate(docs, 1)]

    @staticmethod
    def _sources(labelled: Sequence[tuple[str, Document]], answer: str) -> List[dict]:
        cited = _cited_ids(answer)
        out = []
        for sid, d in labelled:
            if cited and int(sid[1:]) not in cited:
                continue                            # only list what the answer cites
            m = d.metadata
            out.append({
                "id": sid, "company": m["company"], "fiscal_year": m["fiscal_year"],
                "filing_date": m["filing_date"], "section": _section_label(m),
                "page": m["page"], "url": m["source_url"],
                "snippet": _body(d)[:240],
            })
        return out
