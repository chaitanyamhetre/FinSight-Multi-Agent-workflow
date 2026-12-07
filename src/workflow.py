"""
FinSight — LangGraph Workflow

An agentic graph instead of a fixed sequence:

                        ┌──► news_fetcher ──┐
    START ──► router ───┼──► rag_agent ─────┼──► report_writer ──► critic ──┐
                        └──► analyst_agent ─┘          ▲                    │
                                                       └── revise (≤N) ─────┤
                                                                            ▼
                                                                           END

  router          supervisor: picks the minimum set of agents for the request
  fan-out/fan-in  the selected data agents run in PARALLEL
  report_writer   memo (no query) or focused answer (with query)
  critic          deterministic + LLM review; rejected drafts loop back to the
                  writer with concrete issues, bounded by config.max_revisions
  every node      catches its own failure, records it in state, and lets the
                  rest of the graph continue with a clearly-marked gap

Usage:
    pipeline = build_pipeline(config)
    state = pipeline.run("AAPL")                                   # full memo
    state = pipeline.run("AAPL", "What are the main risks?")       # routed question
    for snapshot in pipeline.stream("AAPL"): ...                   # progress updates
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Iterator, Optional, TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from src.config import FinSightConfig
from src.agents.news_agent import NewsAgent
from src.agents.rag_agent import RAGAgent
from src.agents.analyst_agent import AnalystAgent
from src.agents.report_agent import ReportAgent
from src.agents.router_agent import RouterAgent
from src.rag.service import FilingService
from src.agents.critic_agent import CriticAgent


# ── Shared state schema ────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    ticker:         str
    query:          str
    intent:         str                     # "memo" | "question"
    plan:           dict                    # {"news": bool, "rag": bool, "analyst": bool}
    news:           str
    rag_context:    str
    rag_sources:    list                    # citations for the annual-report facts
    financial_data: str
    stock_data:     dict
    ratios:         dict
    report:         str
    critique:       dict
    revisions:      int
    # parallel nodes append to these, so they need a reducer
    errors:         Annotated[list, operator.add]
    trace:          Annotated[list, operator.add]


NOT_REQUESTED = "Not requested for this run."

# graph node name -> plan key
DATA_NODES = {"news_fetcher": "news", "rag_agent": "rag", "analyst_agent": "analyst"}


def _trace(node: str, t0: float, status: str = "ok", note: str = "") -> dict:
    return {"node": node, "status": status, "seconds": round(time.time() - t0, 2), "note": note}


# ── Pipeline ───────────────────────────────────────────────────────────────────

class FinSightPipeline:
    """Holds all agents and the compiled LangGraph app."""

    def __init__(self, config: FinSightConfig, llm: ChatGroq,
                 filings: Optional[FilingService] = None):
        self.config  = config
        self.llm     = llm
        self.filings = filings or FilingService(config)    # lazy: nothing is fetched yet

        self.router_agent  = RouterAgent(llm=llm, config=config)
        self.news_agent    = NewsAgent(llm=llm, config=config)
        self.rag_agent     = RAGAgent(filings=self.filings, llm=llm, config=config)
        self.analyst_agent = AnalystAgent(llm=llm, config=config)
        self.report_agent  = ReportAgent(llm=llm, config=config)
        self.critic_agent  = CriticAgent(llm=llm, config=config)

        self.app = self._build_graph()

    # ── Public API ─────────────────────────────────────────────────────────────

    def _initial_state(self, ticker: str, query: Optional[str]) -> AgentState:
        return {
            "ticker":         ticker.upper().strip(),
            "query":          (query or "").strip(),
            "news":           NOT_REQUESTED,
            "rag_context":    NOT_REQUESTED,
            "financial_data": NOT_REQUESTED,
            "report":         "",
            "revisions":      0,
            "errors":         [],
            "trace":          [],
        }

    def run(self, ticker: str, query: Optional[str] = None, callbacks=None) -> AgentState:
        """Run the graph to completion and return the final state.

        `callbacks` are passed to every LLM call (e.g. a UsageMetadataCallbackHandler
        for token accounting).
        """
        cfg = {"callbacks": callbacks} if callbacks else None
        return self.app.invoke(self._initial_state(ticker, query), config=cfg)

    def stream(self, ticker: str, query: Optional[str] = None) -> Iterator[AgentState]:
        """Yield the full state after every graph step (for progress UIs)."""
        yield from self.app.stream(self._initial_state(ticker, query), stream_mode="values")

    def mermaid(self) -> str:
        """Mermaid source of the graph (paste into the README)."""
        return self.app.get_graph().draw_mermaid()

    # ── Graph construction ─────────────────────────────────────────────────────

    def _build_graph(self):
        cfg = self.config

        # ── router ─────────────────────────────────────────────────────────
        def router_node(state: AgentState) -> dict:
            t0 = time.time()
            decision = self.router_agent.plan(state["ticker"], state.get("query"))
            chosen = [k for k, v in decision["plan"].items() if v]
            return {
                "intent": decision["intent"],
                "plan":   decision["plan"],
                "trace":  [_trace("router", t0, note=f"intent={decision['intent']}, "
                                  f"agents={chosen}. " + " ".join(decision["notes"]))],
            }

        def route_after_router(state: AgentState) -> list[str]:
            selected = [n for n, key in DATA_NODES.items() if state["plan"].get(key)]
            return selected or ["report_writer"]

        # ── data agents (run in parallel) ──────────────────────────────────
        def news_node(state: AgentState) -> dict:
            t0 = time.time()
            try:
                return {"news": self.news_agent.run(state["ticker"]),
                        "trace": [_trace("news_fetcher", t0)]}
            except Exception as e:
                msg = f"news_fetcher: {type(e).__name__}: {e}"
                return {"news": f"News unavailable ({type(e).__name__}).",
                        "errors": [msg], "trace": [_trace("news_fetcher", t0, "failed", msg)]}

        def rag_node(state: AgentState) -> dict:
            t0 = time.time()
            try:
                if state.get("intent") == "question" and state.get("query"):
                    ans = self.rag_agent.run_with_sources(state["ticker"], state["query"])
                else:
                    ans = self.rag_agent.summarise_with_sources(state["ticker"])
                note = f"{len(ans.sources)} source(s)" if ans.available else "no 10-K available"
                return {"rag_context": ans.formatted(), "rag_sources": ans.sources,
                        "trace": [_trace("rag_agent", t0, note=note)]}
            except Exception as e:
                msg = f"rag_agent: {type(e).__name__}: {e}"
                return {"rag_context": f"Annual report context unavailable ({type(e).__name__}).",
                        "errors": [msg], "trace": [_trace("rag_agent", t0, "failed", msg)]}

        def analyst_node(state: AgentState) -> dict:
            t0 = time.time()
            try:
                out = self.analyst_agent.analyse(state["ticker"])   # retries inside
                return {"financial_data": out["text"], "stock_data": out["stock_data"],
                        "ratios": out["ratios"], "trace": [_trace("analyst_agent", t0)]}
            except Exception as e:
                msg = f"analyst_agent: {type(e).__name__}: {e}"
                return {"financial_data": f"Live financial data unavailable: {e}",
                        "errors": [msg], "trace": [_trace("analyst_agent", t0, "failed", msg)]}

        # ── writer ─────────────────────────────────────────────────────────
        def writer_node(state: AgentState) -> dict:
            t0 = time.time()
            previous = state.get("report", "")
            is_revision = bool(previous)
            feedback = "\n".join(f"- {i}" for i in (state.get("critique") or {}).get("issues", [])) \
                if is_revision else ""
            common = dict(
                ticker=state["ticker"], news=state["news"],
                rag_context=state["rag_context"], financial_data=state["financial_data"],
                previous_draft=previous if is_revision else "", feedback=feedback,
            )
            try:
                if state.get("intent") == "question" and state.get("query"):
                    report = self.report_agent.answer(query=state["query"], **common)
                else:
                    report = self.report_agent.run(**common)
            except Exception as e:
                msg = f"report_writer: {type(e).__name__}: {e}"
                return {"report": previous or f"Report generation failed: {e}",
                        "errors": [msg], "trace": [_trace("report_writer", t0, "failed", msg)]}
            return {
                "report":    report,
                "revisions": state.get("revisions", 0) + (1 if is_revision else 0),
                "trace":     [_trace("report_writer", t0, note="revision" if is_revision else "draft")],
            }

        # ── critic ─────────────────────────────────────────────────────────
        def critic_node(state: AgentState) -> dict:
            t0 = time.time()
            try:
                critique = self.critic_agent.review(
                    report=state["report"], intent=state.get("intent", "memo"),
                    news=state["news"], rag_context=state["rag_context"],
                    financial_data=state["financial_data"],
                )
            except Exception as e:
                critique = {"approved": True, "issues": [f"(critic unavailable: {type(e).__name__})"],
                            "ungrounded_numbers": [], "missing_sections": []}
            note = "approved" if critique["approved"] else f"rejected: {len(critique['issues'])} issue(s)"
            return {"critique": critique, "trace": [_trace("critic", t0, note=note)]}

        def route_after_critic(state: AgentState) -> str:
            # a failed writer (no new draft) must not loop forever
            writer_failed = bool(state.get("errors")) and any(
                e.startswith("report_writer") for e in state["errors"])
            if (not state["critique"]["approved"]
                    and state.get("revisions", 0) < cfg.max_revisions
                    and not writer_failed):
                return "revise"
            return "end"

        # ── wire the graph ─────────────────────────────────────────────────
        g = StateGraph(AgentState)
        g.add_node("router",        router_node)
        g.add_node("news_fetcher",  news_node)
        g.add_node("rag_agent",     rag_node)
        g.add_node("analyst_agent", analyst_node)
        g.add_node("report_writer", writer_node)
        g.add_node("critic",        critic_node)

        g.set_entry_point("router")
        g.add_conditional_edges(
            "router", route_after_router,
            ["news_fetcher", "rag_agent", "analyst_agent", "report_writer"],
        )
        # Selected branches finish in the same step, so the writer fires once.
        for node in DATA_NODES:
            g.add_edge(node, "report_writer")
        g.add_edge("report_writer", "critic")
        g.add_conditional_edges("critic", route_after_critic,
                                {"revise": "report_writer", "end": END})
        return g.compile()


# ── Convenience factory ────────────────────────────────────────────────────────

def build_pipeline(config: FinSightConfig) -> FinSightPipeline:
    """
    Create the pipeline. No documents are indexed up front: each ticker's latest
    10-K is fetched from SEC EDGAR, indexed and cached on first use.
    """
    config.apply_env().set_groq_env()
    llm = ChatGroq(model=config.llm_model, temperature=config.llm_temperature)
    print("✅ Pipeline ready.")
    return FinSightPipeline(config=config, llm=llm)
