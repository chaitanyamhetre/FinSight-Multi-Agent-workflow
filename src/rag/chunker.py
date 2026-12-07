"""
FinSight — section-aware chunking

Chunks never cross a section boundary (a risk-factor paragraph is never glued to
the start of MD&A), and every chunk carries the metadata needed for filtering
and citations: ticker, company, fiscal year, item, section title, page, URL.

Each chunk's text starts with a one-line context header, e.g.
    "Apple Inc. | 10-K FY2024 | Item 1A: Risk Factors"
which helps both the embedding model and BM25 know where a passage came from.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.edgar import FilingRef
from src.rag.parser import ParsedFiling

# Bump when parsing/chunking logic changes: invalidates cached indexes.
PIPELINE_VERSION = "1"

# Mostly boilerplate or "incorporated by reference to the proxy statement".
SKIP_ITEMS = {"10", "11", "12", "13", "14", "15", "16"}

MIN_CHUNK_CHARS = 60


def chunk_filing(
    parsed:        ParsedFiling,
    ref:           FilingRef,
    chunk_size:    int = 1000,
    chunk_overlap: int = 150,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    docs: List[Document] = []
    n = 0
    for section in parsed.sections:
        if section.item in SKIP_ITEMS:
            continue
        section_text = parsed.section_text(section)
        label = "Full document" if section.item == "FULL" else f"Item {section.item}: {section.title}"
        header = f"{ref.company} | 10-K FY{ref.fiscal_year} | {label}"

        for piece in splitter.create_documents([section_text]):
            body = piece.page_content.strip()
            if len(body) < MIN_CHUNK_CHARS:
                continue
            offset = section.start + piece.metadata.get("start_index", 0)
            docs.append(Document(
                page_content=f"{header}\n{body}",
                metadata={
                    "chunk_id":      f"{ref.ticker}-{ref.accession}-{n}",
                    "ticker":        ref.ticker,
                    "company":       ref.company,
                    "cik":           ref.cik,
                    "form":          ref.form,
                    "fiscal_year":   ref.fiscal_year,
                    "filing_date":   ref.filing_date,
                    "accession":     ref.accession,
                    "source_url":    ref.url,
                    "item":          section.item,
                    "section_title": section.title,
                    "page":          parsed.page_at(offset) if parsed.has_pages else None,
                    "char_start":    offset,
                },
            ))
            n += 1
    return docs
