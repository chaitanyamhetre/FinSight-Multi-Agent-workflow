"""
End-to-end checks on the full memo pipeline: cost, speed, reliability, grounding.

    python -m evals.run_pipeline_eval --tickers AAPL MSFT NVDA
    python -m evals.run_pipeline_eval --tickers AAPL MSFT --variants full no_critic_loop no_rag --repeats 2

Variants (same tickers, same code, one switch changed):
    full             the production pipeline
    no_critic_loop   critic reviews once but the writer is never sent back (max_revisions=0)
    no_rag           annual-report search switched off (RAG skipped)

Measured per run (all computed from the run itself, no judge model):
    latency_s, per-node seconds, input/output tokens, revisions, critic verdict,
    failed nodes, ungrounded_numbers, missing_sections, citations_in_memo,
    citation_validity.

IMPORTANT: "ungrounded_numbers" is a heuristic (numbers in the memo found in none of
the source text, 1% tolerance). Derived figures and rounding can trip it, so use it to
COMPARE variants, not as an absolute error rate. These metrics do NOT measure whether
the memo is good: the final memos are saved under results/<name>_reports/ so you (or a
second reader) can compare variants blind.

Memos are not financial advice and the "full" vs "no_rag" difference here is about
grounding, citations, cost and latency, not investment quality.
"""
from __future__ import annotations

import argparse
import dataclasses
import re
import statistics
import time
from pathlib import Path
from typing import Dict, List

from evals.common import RESULTS_DIR, make_config, write_results
from src.agents.critic_agent import find_ungrounded_numbers

VARIANTS = {
    "full":           {},
    "no_critic_loop": {"max_revisions": 0},
    "no_rag":         {"rag_supported_tickers": []},
}
_CITE = re.compile(r"\[(S\d+(?:[,\s]*S\d+)*)\]")


def summarise_run(state: dict, latency: float, usage: dict) -> dict:
    """Metrics for one finished run. Pure function of the final state."""
    report = state.get("report", "") or ""
    sources_text = "\n".join(str(state.get(k, "")) for k in ("news", "rag_context", "financial_data"))

    cited = {int(n) for grp in _CITE.findall(report) for n in re.findall(r"S(\d+)", grp)}
    available = {int(n) for n in re.findall(r"^S(\d+):", state.get("rag_context", "") or "", re.M)}
    validity = (len(cited & available) / len(cited)) if cited else float("nan")

    node_seconds: Dict[str, float] = {}
    for t in state.get("trace", []):
        node_seconds[t["node"]] = node_seconds.get(t["node"], 0.0) + t["seconds"]

    crit = state.get("critique") or {}
    in_tok = sum(v.get("input_tokens", 0) for v in usage.values())
    out_tok = sum(v.get("output_tokens", 0) for v in usage.values())
    return {
        "latency_s": round(latency, 2),
        "node_seconds": {k: round(v, 2) for k, v in node_seconds.items()},
        "input_tokens": in_tok, "output_tokens": out_tok,
        "revisions": state.get("revisions", 0),
        "critic_approved": bool(crit.get("approved", False)),
        "failed_nodes": [t["node"] for t in state.get("trace", []) if t["status"] == "failed"],
        "ungrounded_numbers": len(find_ungrounded_numbers(report, sources_text)),
        "missing_sections": len([n for n in range(1, 8)
                                 if not re.search(rf"^#+\s*{n}\.", report, re.M)]),
        "citations_in_memo": len(cited),
        "citation_validity": validity,
        "report_chars": len(report),
    }


def _agg(vals: List[float], fn):
    vals = [v for v in vals if v == v]
    return fn(vals) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["full"])
    ap.add_argument("--repeats", type=int, default=1, help="LLM output varies; repeat to see the spread")
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between runs (rate limits)")
    ap.add_argument("--name", default="pipeline")
    args = ap.parse_args()

    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from langchain_groq import ChatGroq

    from src.rag.service import FilingService
    from src.workflow import FinSightPipeline

    base = make_config()
    if not base.groq_api_key:
        raise SystemExit("Set GROQ_API_KEY.")
    base.set_groq_env()
    llm = ChatGroq(model=base.llm_model, temperature=base.llm_temperature, max_retries=6)
    service = FilingService(base)

    reports_dir = RESULTS_DIR / f"{args.name}_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    runs: List[dict] = []

    for ticker in [t.upper() for t in args.tickers]:
        for variant in args.variants:
            cfg = dataclasses.replace(base, **VARIANTS[variant])
            pipeline = FinSightPipeline(cfg, llm, filings=service)
            for rep in range(1, args.repeats + 1):
                cb = UsageMetadataCallbackHandler()
                print(f"\n--- {ticker} / {variant} / run {rep} ---")
                t0 = time.time()
                state = pipeline.run(ticker, callbacks=[cb])
                latency = time.time() - t0
                rec = {"ticker": ticker, "variant": variant, "repeat": rep,
                       **summarise_run(state, latency, cb.usage_metadata)}
                runs.append(rec)
                (reports_dir / f"{ticker}_{variant}_{rep}.md").write_text(
                    state.get("report", ""), encoding="utf-8")
                print(f"  {rec['latency_s']}s, {rec['input_tokens']}+{rec['output_tokens']} tokens, "
                      f"revisions={rec['revisions']}, approved={rec['critic_approved']}, "
                      f"failed={rec['failed_nodes']}")
                time.sleep(args.sleep)

    md = render_markdown(runs, args.variants)
    jpath, mpath = write_results(args.name, {"runs": runs}, md)
    print("\n" + md)
    print(f"Saved: {jpath}\n       {mpath}\nMemos for blind review: {reports_dir}")


def render_markdown(runs: List[dict], variants: List[str]) -> str:
    lines = ["# Pipeline evaluation", "",
             "Per variant: median across runs (rates are over runs). "
             "`ungrounded_numbers` is a heuristic: compare variants, do not read it as an error rate.", "",
             "| variant | runs | latency s | input tok | output tok | revisions | critic approved | "
             "runs with failed node | ungrounded numbers | missing sections | citations | citation validity |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        if not rs:
            continue
        med = lambda key: _agg([r[key] for r in rs], statistics.median)
        rate = lambda f: sum(1 for r in rs if f(r)) / len(rs)
        lines.append(
            f"| {v} | {len(rs)} | {med('latency_s'):.1f} | {med('input_tokens'):.0f} | "
            f"{med('output_tokens'):.0f} | {med('revisions'):.1f} | {rate(lambda r: r['critic_approved']):.0%} | "
            f"{rate(lambda r: bool(r['failed_nodes'])):.0%} | {med('ungrounded_numbers'):.1f} | "
            f"{med('missing_sections'):.1f} | {med('citations_in_memo'):.1f} | "
            f"{med('citation_validity'):.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
