"""
FinSight — Critic Agent

Reviews the report writer's draft before it is returned. Two layers:

  1. Deterministic checks (no LLM, cheap, reproducible)
       - all 7 memo sections present
       - numbers in the draft that appear in NONE of the source material
  2. LLM review against the source material (unsupported claims,
     contradictions, recommendation not justified by the evidence)

If the draft is not approved, the workflow sends the issues back to the
report writer (bounded by config.max_revisions).
"""

from __future__ import annotations

import re
from typing import List

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.config import FinSightConfig


class Review(BaseModel):
    approved: bool = Field(description="True only if there are no material problems.")
    issues: List[str] = Field(
        default_factory=list,
        description="Each problem as a short, actionable instruction for the writer.",
    )


_REVIEW_PROMPT = """
You are a strict reviewer of a financial {kind}. Check it ONLY against the
SOURCE MATERIAL below.

Reject (approved=false) if any of these hold:
- a claim or figure is not supported by the source material
- a figure contradicts the source material
- the recommendation or conclusion is not justified by evidence shown
- a derived number (target price, upside %) has no visible calculation

Automated findings already detected: {auto_issues}

Write each problem as a short instruction to the writer.

=== {kind_upper} ===
{report}

=== SOURCE MATERIAL ===
NEWS:
{news}

ANNUAL REPORT (RAG):
{rag_context}

FINANCIAL DATA:
{financial_data}
""".strip()


_NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def extract_numbers(text: str) -> list[tuple[float, bool]]:
    """Return (value, has_decimal_point) for every number in text."""
    out = []
    for m in _NUM.finditer(text or ""):
        raw = m.group(0).replace(",", "")
        try:
            out.append((float(raw), "." in raw))
        except ValueError:
            continue
    return out


def find_ungrounded_numbers(report: str, sources: str) -> list[float]:
    """
    Numbers in `report` that match nothing in `sources` (1% / 0.05 tolerance).

    Ignored: years, and small whole numbers (section numbers, counts).
    """
    source_vals = [v for v, _ in extract_numbers(sources)]
    ungrounded: list[float] = []
    for value, has_dec in extract_numbers(report):
        is_year = (not has_dec) and 1900 <= value <= 2100
        if is_year or not (has_dec or value >= 100):
            continue
        grounded = any(abs(value - s) <= max(0.05, 0.01 * abs(s)) for s in source_vals)
        if not grounded and value not in ungrounded:
            ungrounded.append(value)
    return ungrounded


class CriticAgent:
    """Approves a draft or returns concrete issues for revision."""

    def __init__(self, llm: ChatGroq, config: FinSightConfig):
        self.llm    = llm
        self.config = config

    def review(
        self,
        report: str,
        intent: str,
        news: str,
        rag_context: str,
        financial_data: str,
    ) -> dict:
        sources = f"{news}\n{rag_context}\n{financial_data}"

        missing = []
        if intent == "memo":
            missing = [
                n for n in range(1, 8)
                if not re.search(rf"^#+\s*{n}\.", report, flags=re.MULTILINE)
            ]
        ungrounded = find_ungrounded_numbers(report, sources)

        auto_issues: list[str] = []
        if missing:
            auto_issues.append(f"Missing memo sections: {missing}.")
        if len(ungrounded) > self.config.critic_max_ungrounded:
            auto_issues.append(
                f"These numbers do not appear in the source data: {ungrounded[:8]}. "
                "Remove them, or label them as estimates and show the calculation."
            )

        llm_approved, llm_issues = True, []
        try:
            kind = "investment memo" if intent == "memo" else "answer"
            review: Review = self.llm.with_structured_output(Review).invoke(
                _REVIEW_PROMPT.format(
                    kind=kind,
                    kind_upper=kind.upper(),
                    auto_issues=auto_issues or "none",
                    report=report,
                    news=news,
                    rag_context=rag_context,
                    financial_data=financial_data,
                )
            )
            llm_approved, llm_issues = review.approved, list(review.issues)
        except Exception as e:  # reviewer failure must not block delivery
            llm_issues = []
            auto_issues.append(f"(LLM review unavailable: {type(e).__name__})")

        approved = llm_approved and not any(
            i for i in auto_issues if not i.startswith("(LLM review unavailable")
        )
        return {
            "approved":            approved,
            "issues":              auto_issues + llm_issues,
            "ungrounded_numbers":  ungrounded,
            "missing_sections":    missing,
        }
