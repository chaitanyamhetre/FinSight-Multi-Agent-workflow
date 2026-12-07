"""
Graph-behaviour tests. No network, no API keys: agents are replaced by fakes,
so these check the ORCHESTRATION (routing, parallelism, retries, critic loop).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import FinSightConfig
from src.workflow import FinSightPipeline
from src.agents.router_agent import RouterAgent
from src.agents.rag_agent import RAGAnswer
from src.agents.critic_agent import find_ungrounded_numbers


SRC = {"id": "S1", "company": "Acme", "fiscal_year": "2024", "filing_date": "2024-11-01",
       "section": "Item 7", "page": 3, "url": "https://sec.gov/x", "snippet": "..."}


class Calls(list):
    pass


def make_pipeline(plan=None, intent="memo", critic_results=None,
                  analyst_fails=False, max_revisions=2):
    cfg = FinSightConfig(groq_api_key="x", max_revisions=max_revisions)
    calls = Calls()
    critic_results = list(critic_results or [{"approved": True, "issues": []}])

    class Router:
        def plan(self, ticker, query=None):
            return {"intent": intent,
                    "plan": plan or {"news": True, "rag": True, "analyst": True},
                    "notes": []}

    class News:
        def run(self, t): calls.append("news"); return "NEWS 12.5"

    class RAG:
        def summarise_with_sources(self, t):
            calls.append("rag")
            return RAGAnswer(t, "RAG 99.9", [SRC])
        def run_with_sources(self, t, q):
            calls.append("rag_q")
            return RAGAnswer(t, "RAG ANSWER", [SRC])

    class Analyst:
        def analyse(self, t):
            calls.append("analyst")
            if analyst_fails:
                raise RuntimeError("yfinance down")
            return {"text": "FIN 1.5", "stock_data": {"a": 1}, "ratios": {"pe_ratio": 30.0}}

    class Report:
        def run(self, **kw): calls.append(("write", bool(kw["feedback"]))); return "# memo"
        def answer(self, **kw): calls.append(("answer", bool(kw["feedback"]))); return "answer"

    class Critic:
        def review(self, **kw):
            calls.append("critic")
            base = {"ungrounded_numbers": [], "missing_sections": []}
            res = critic_results.pop(0) if len(critic_results) > 1 else critic_results[0]
            return {**base, **res}

    p = object.__new__(FinSightPipeline)
    p.config = cfg
    p.router_agent, p.news_agent, p.rag_agent = Router(), News(), RAG()
    p.analyst_agent, p.report_agent, p.critic_agent = Analyst(), Report(), Critic()
    p.app = p._build_graph()
    return p, calls


def test_memo_runs_all_agents_and_writer_fires_once():
    p, calls = make_pipeline()
    s = p.run("AAPL")
    assert {"news", "rag", "analyst"} <= set(calls)
    assert calls.count(("write", False)) == 1
    assert s["critique"]["approved"] and s["revisions"] == 0
    assert s["stock_data"] == {"a": 1}


def test_router_can_skip_agents():
    p, calls = make_pipeline(plan={"news": False, "rag": False, "analyst": True},
                             intent="question")
    s = p.run("AAPL", "What is the P/E?")
    assert "news" not in calls and "rag" not in calls and "rag_q" not in calls
    assert "analyst" in calls and ("answer", False) in calls
    assert s["news"] == "Not requested for this run."


def test_critic_loop_is_bounded():
    reject = {"approved": False, "issues": ["bad number"]}
    p, calls = make_pipeline(critic_results=[reject], max_revisions=2)
    s = p.run("AAPL")
    writes = [c for c in calls if isinstance(c, tuple)]
    assert len(writes) == 3                     # 1 draft + 2 revisions
    assert writes[1] == ("write", True)         # revisions receive feedback
    assert s["revisions"] == 2 and not s["critique"]["approved"]


def test_critic_loop_stops_when_approved():
    p, calls = make_pipeline(critic_results=[{"approved": False, "issues": ["x"]},
                                             {"approved": True, "issues": []}])
    s = p.run("AAPL")
    assert s["revisions"] == 1 and s["critique"]["approved"]


def test_agent_failure_degrades_gracefully():
    p, calls = make_pipeline(analyst_fails=True)
    s = p.run("AAPL")
    assert s["report"] == "# memo"
    assert any("analyst_agent" in e for e in s["errors"])
    assert "unavailable" in s["financial_data"]
    assert any(t["node"] == "analyst_agent" and t["status"] == "failed" for t in s["trace"])


def test_router_allows_rag_for_any_ticker_by_default():
    class LLM:  # never called when there is no query
        pass
    d = RouterAgent(LLM(), FinSightConfig(groq_api_key="x")).plan("NVDA", None)
    assert d["intent"] == "memo" and all(d["plan"].values())


def test_router_guard_applies_when_rag_is_restricted():
    class LLM:
        pass
    cfg = FinSightConfig(groq_api_key="x", rag_supported_tickers=["AAPL"])
    d = RouterAgent(LLM(), cfg).plan("NVDA", None)
    assert d["plan"]["rag"] is False and d["plan"]["news"] and d["plan"]["analyst"]


def test_rag_sources_reach_final_state():
    p, _ = make_pipeline()
    assert p.run("AAPL")["rag_sources"] == [SRC]


def test_ungrounded_number_detection():
    sources = "Price $307.34, P/E 37.2, revenue growth 16.6%"
    memo = "Price 307.34, P/E 37.16 (rounded), growth 16.6%, target price 325.00 in 2025"
    assert find_ungrounded_numbers(memo, sources) == [325.0]
