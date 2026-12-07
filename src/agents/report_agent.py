"""
FinSight — Report Writer Agent

Two output modes:
  run()     full 7-section investment memo
  answer()  short, focused answer to a specific user question

Both accept `previous_draft` + `feedback` so the critic can send a draft back
for revision.
"""

from __future__ import annotations

from langchain_groq import ChatGroq

from src.config import FinSightConfig


_RULES = """
Rules:
- Use only figures that appear in the data above.
- If you derive a number (upside %, target price), show the calculation inline
  and label it as an estimate.
- If a section of the data says it is unavailable or was not requested, say so
  instead of inventing content.
- Facts from the annual report carry [S#] citation markers. Keep those markers
  next to the claims you take from them, and end with a "## Sources" list that
  copies the matching lines from the SOURCES block (only the ones you cited).
""".strip()


_MEMO_TEMPLATE = """
You are a senior financial analyst at a top investment bank.
Using the research below, write a professional investment memo for {ticker}.

## RECENT NEWS & SENTIMENT
{news}

## FROM ANNUAL REPORT (RAG)
{rag_context}

## FINANCIAL DATA & RATIO ANALYSIS
{financial_data}

Write a structured investment memo in markdown with these exact sections:

# Investment Memo: {ticker}

## 1. Executive Summary
## 2. Company Overview
## 3. Financial Health
## 4. News & Sentiment Analysis
## 5. Risks
## 6. Valuation Assessment
## 7. Recommendation (Buy / Hold / Sell)

Be concise, professional, and data-driven.

{rules}
""".strip()


_ANSWER_TEMPLATE = """
You are a senior financial analyst. Answer the question about {ticker} using
only the research below. Be concise and direct.

QUESTION: {query}

## RECENT NEWS & SENTIMENT
{news}

## FROM ANNUAL REPORT (RAG)
{rag_context}

## FINANCIAL DATA & RATIO ANALYSIS
{financial_data}

{rules}
""".strip()


def _revision_block(previous_draft: str, feedback: str) -> str:
    # Plain concatenation (not str.format) so braces in the draft are safe.
    return (
        "\n\n---\nREVISION REQUIRED. A reviewer rejected your previous draft.\n"
        "Fix every issue below and return the complete corrected text.\n\n"
        f"ISSUES:\n{feedback}\n\nPREVIOUS DRAFT:\n{previous_draft}"
    )


class ReportAgent:
    """Generates a memo or a focused answer from aggregated agent outputs."""

    def __init__(self, llm: ChatGroq, config: FinSightConfig):
        self.llm    = llm
        self.config = config

    def run(
        self,
        ticker:         str,
        news:           str,
        rag_context:    str,
        financial_data: str,
        previous_draft: str = "",
        feedback:       str = "",
    ) -> str:
        """Return the investment memo as a markdown string."""
        print(f"  [ReportAgent] Writing investment memo for {ticker}...")
        prompt = _MEMO_TEMPLATE.format(
            ticker=ticker, news=news, rag_context=rag_context,
            financial_data=financial_data, rules=_RULES,
        )
        if feedback:
            prompt += _revision_block(previous_draft, feedback)
        return self.llm.invoke(prompt).content

    def answer(
        self,
        ticker:         str,
        query:          str,
        news:           str,
        rag_context:    str,
        financial_data: str,
        previous_draft: str = "",
        feedback:       str = "",
    ) -> str:
        """Return a short answer to a specific question."""
        print(f"  [ReportAgent] Answering question for {ticker}...")
        prompt = _ANSWER_TEMPLATE.format(
            ticker=ticker, query=query, news=news, rag_context=rag_context,
            financial_data=financial_data, rules=_RULES,
        )
        if feedback:
            prompt += _revision_block(previous_draft, feedback)
        return self.llm.invoke(prompt).content
