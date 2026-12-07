"""
FinSight — Router (Supervisor) Agent

Decides WHICH specialist agents a request needs, instead of always running
the same fixed sequence.

  - No query            -> full investment memo, every agent runs.
  - Specific question   -> an LLM picks the minimum set of agents needed.

Deterministic guards are applied after the LLM decision, so a bad LLM answer
can never route to an agent that is disabled (e.g. RAG when the deployment
restricts annual-report search to a list of tickers).
"""

from __future__ import annotations

from typing import Literal

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.config import FinSightConfig


class RoutingDecision(BaseModel):
    intent: Literal["memo", "question"] = Field(
        description="'memo' for a full investment memo, 'question' for a specific question."
    )
    run_news: bool = Field(description="Needs recent news / sentiment.")
    run_rag: bool = Field(description="Needs facts from the company's 10-K annual report.")
    run_analyst: bool = Field(description="Needs live price, valuation or financial ratios.")
    reasoning: str = Field(description="One short sentence explaining the choice.")


_ROUTER_PROMPT = """
You are the supervisor of a financial research team. Decide which specialists
must run to answer the request for {ticker}.

Specialists:
- news:    latest headlines and sentiment (recent events, market mood, announcements)
- rag:     facts from the 10-K annual report (business model, segments, risk factors,
           strategy, historical cash flow, legal matters)
- analyst: live market data and ratios (price, P/E, margins, ROE, leverage, growth)

Rules:
- Choose the MINIMUM set that can answer the request well.
- If the user wants a full report / memo / recommendation, intent is "memo".
- Otherwise intent is "question".

Request: {query}
""".strip()


class RouterAgent:
    """Chooses which agents run for a given ticker + optional user query."""

    def __init__(self, llm: ChatGroq, config: FinSightConfig):
        self.llm    = llm
        self.config = config

    def plan(self, ticker: str, query: str | None = None) -> dict:
        """
        Returns:
            {
              "intent": "memo" | "question",
              "plan":   {"news": bool, "rag": bool, "analyst": bool},
              "notes":  [str, ...]      # human-readable routing explanation
            }
        """
        ticker = ticker.upper()
        query  = (query or "").strip()
        notes: list[str] = []

        if not query:
            intent = "memo"
            plan   = {"news": True, "rag": True, "analyst": True}
            notes.append("No query given: full memo requested.")
        else:
            try:
                decision = self.llm.with_structured_output(RoutingDecision).invoke(
                    _ROUTER_PROMPT.format(ticker=ticker, query=query)
                )
                intent = decision.intent
                plan   = {
                    "news":    decision.run_news,
                    "rag":     decision.run_rag,
                    "analyst": decision.run_analyst,
                }
                notes.append(f"Router: {decision.reasoning}")
            except Exception as e:  # LLM or parsing failure -> safe default
                intent = "memo"
                plan   = {"news": True, "rag": True, "analyst": True}
                notes.append(f"Router LLM failed ({type(e).__name__}); running all agents.")

        # ── Deterministic guards ──────────────────────────────────────────
        if intent == "memo":
            plan = {"news": True, "rag": True, "analyst": True}

        supported = self.config.rag_supported_tickers      # None = any ticker (EDGAR)
        rag_ok = supported is None or ticker in supported
        if plan["rag"] and not rag_ok:
            plan["rag"] = False
            notes.append(f"RAG is restricted to {supported}; skipped for {ticker}.")

        if not any(plan.values()):
            fallback = "rag" if rag_ok else "analyst"
            plan[fallback] = True
            notes.append(f"Router selected nothing: defaulting to {fallback}.")

        return {"intent": intent, "plan": plan, "notes": notes}
