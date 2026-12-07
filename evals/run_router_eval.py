"""
Router evaluation: does the supervisor pick the right agents for a question?

    python -m evals.run_router_eval

Reads YOUR labelled questions from evals/router_gold.jsonl, one JSON object per line:

    {"id": "r001", "ticker": "AAPL", "question": "...",
     "expected": {"news": false, "rag": true, "analyst": false},
     "intent": "question"}

"expected" is the MINIMUM set of agents that can answer the question well; you decide it
(news = recent events/sentiment, rag = the 10-K, analyst = live price and ratios).
"intent" is optional ("question" by default; use "memo" for requests for a full report).

Reported: exact-set accuracy, per-agent precision/recall, over-routing (extra agents
that cost time and tokens) and under-routing (a needed agent was skipped; this hurts
answer quality), plus every mismatch for manual review.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from evals.common import EVAL_DIR, make_config, mean_ci, write_results

AGENTS = ("news", "rag", "analyst")


def load_router_gold(path: Path) -> List[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        exp = r.get("expected")
        if not (isinstance(exp, dict) and set(exp) == set(AGENTS) and all(isinstance(v, bool) for v in exp.values())):
            raise ValueError(f"{path.name}:{n}: 'expected' must be a dict of booleans for {list(AGENTS)}")
        if not r.get("question") or not r.get("ticker") or not r.get("id"):
            raise ValueError(f"{path.name}:{n}: id, ticker and question are required")
        r.setdefault("intent", "question")
        rows.append(r)
    return rows


def score(rows: List[dict]) -> dict:
    """rows carry 'expected', 'predicted' (dicts of bool) and intent fields."""
    n = len(rows)
    exact = [1.0 if r["predicted"] == r["expected"] else 0.0 for r in rows]
    per_agent: Dict[str, dict] = {}
    for a in AGENTS:
        tp = sum(1 for r in rows if r["predicted"][a] and r["expected"][a])
        fp = sum(1 for r in rows if r["predicted"][a] and not r["expected"][a])
        fn = sum(1 for r in rows if not r["predicted"][a] and r["expected"][a])
        per_agent[a] = {"precision": tp / (tp + fp) if tp + fp else float("nan"),
                        "recall": tp / (tp + fn) if tp + fn else float("nan"),
                        "false_positives": fp, "false_negatives": fn}
    over = sum(1 for r in rows if any(r["predicted"][a] and not r["expected"][a] for a in AGENTS))
    under = sum(1 for r in rows if any(r["expected"][a] and not r["predicted"][a] for a in AGENTS))
    extra_calls = sum(sum(r["predicted"][a] and not r["expected"][a] for a in AGENTS) for r in rows)
    m, lo, hi = mean_ci(exact)
    return {"n": n, "exact_match": {"mean": m, "ci_low": lo, "ci_high": hi},
            "intent_accuracy": sum(1 for r in rows if r["predicted_intent"] == r["intent"]) / n,
            "over_routed_questions": over, "under_routed_questions": under,
            "extra_agent_calls": extra_calls, "per_agent": per_agent}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=str(EVAL_DIR / "router_gold.jsonl"))
    ap.add_argument("--sleep", type=float, default=1.5)
    ap.add_argument("--name", default="router")
    args = ap.parse_args()

    path = Path(args.gold)
    if not path.exists():
        raise SystemExit(f"{path} not found. See evals/README.md (router labels).")
    gold = load_router_gold(path)
    if not gold:
        raise SystemExit(f"{path} is empty.")

    from langchain_groq import ChatGroq
    from src.agents.router_agent import RouterAgent

    cfg = make_config()
    if not cfg.groq_api_key:
        raise SystemExit("Set GROQ_API_KEY.")
    cfg.set_groq_env()
    router = RouterAgent(ChatGroq(model=cfg.llm_model, temperature=0, max_retries=6), cfg)

    rows = []
    for g in gold:
        d = router.plan(g["ticker"], g["question"] if g["intent"] == "question" else None)
        rows.append({**g, "predicted": d["plan"], "predicted_intent": d["intent"], "notes": d["notes"]})
        time.sleep(args.sleep)

    s = score(rows)
    mism = [r for r in rows if r["predicted"] != r["expected"]]
    md = render_markdown(s, mism)
    jpath, mpath = write_results(args.name, {"summary": s, "rows": rows}, md)
    print(md)
    print(f"Saved: {jpath}\n       {mpath}")


def render_markdown(s: dict, mismatches: List[dict]) -> str:
    em = s["exact_match"]
    lines = ["# Router evaluation", "",
             f"Questions: {s['n']}. Exact-set accuracy: {em['mean']:.3f} [{em['ci_low']:.2f}-{em['ci_high']:.2f}]. "
             f"Intent accuracy: {s['intent_accuracy']:.3f}.",
             f"Over-routed (extra agent ran): {s['over_routed_questions']} questions, "
             f"{s['extra_agent_calls']} unnecessary agent calls. "
             f"Under-routed (needed agent skipped): {s['under_routed_questions']} questions.", "",
             "| agent | precision | recall | false positives | false negatives |", "|---|---|---|---|---|"]
    for a, v in s["per_agent"].items():
        lines.append(f"| {a} | {v['precision']:.2f} | {v['recall']:.2f} | {v['false_positives']} | {v['false_negatives']} |")
    if mismatches:
        lines += ["", "## Mismatches", ""]
        for r in mismatches:
            lines.append(f"- **{r['id']}** ({r['ticker']}): {r['question']}  \n"
                         f"  expected {r['expected']}, got {r['predicted']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
