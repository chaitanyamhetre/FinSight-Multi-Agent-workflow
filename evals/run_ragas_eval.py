"""
Generation-quality evaluation with Ragas (https://github.com/explodinggradients/ragas).

    python -m evals.run_ragas_eval                                  # production retrieval setting
    python -m evals.run_ragas_eval --modes dense hybrid hybrid_rerank
    python -m evals.run_ragas_eval --metrics faithfulness context_recall --limit 10

For each approved gold question the real RAG agent answers it from the real 10-K
(EDGAR -> hybrid search -> cited answer). Ragas then scores, with an LLM judge:

    faithfulness         is every claim in the answer supported by the retrieved passages?
    context_precision    are the relevant passages ranked ahead of the irrelevant ones?
    context_recall       do the retrieved passages contain what the reference answer needs?
    answer_relevancy     does the answer address the question?
    factual_correctness  does the answer agree with YOUR reference answer?

How to read the numbers:
  * The judge is an LLM (default: the same Groq model that answers). Scores are good for
    COMPARING configurations on the same questions; they are not ground truth. Spot-check
    a few low scores by hand (per-question answers are saved).
  * Samples the judge failed to score are NaN. They are excluded from the mean and
    reported as "valid/total" so a rate-limit storm cannot silently inflate a score.
  * Unanswerable questions are not scored by Ragas; their answers are saved for you to
    read: a good answer says the filing does not contain the information.
"""
from __future__ import annotations

import argparse
import dataclasses
import re
import time
import warnings
from typing import Dict, List

from evals.common import load_gold, make_config, mean_ci, write_results

warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

MODE_ARGS = {"dense": ("dense", False), "bm25": ("bm25", False),
             "hybrid": ("hybrid", False), "hybrid_rerank": ("hybrid", True)}
METRIC_KEYS = ["faithfulness", "context_precision", "context_recall",
               "answer_relevancy", "factual_correctness"]
# our key -> Ragas column name
COLUMN = {"faithfulness": "faithfulness",
          "context_precision": "llm_context_precision_with_reference",
          "context_recall": "context_recall",
          "answer_relevancy": "answer_relevancy",
          "factual_correctness": "factual_correctness"}

_CITATION = re.compile(r"\s*\[(?:S\d+[,\s]*)+\]")


def strip_citations(text: str) -> str:
    """Remove [S1]-style markers so the judge scores the claim text, not the markers."""
    return _CITATION.sub("", text).strip()


def build_metrics(keys: List[str]):
    from ragas.metrics import (FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference,
                               LLMContextRecall, ResponseRelevancy)
    factory = {"faithfulness": Faithfulness,
               "context_precision": LLMContextPrecisionWithReference,
               "context_recall": LLMContextRecall,
               "answer_relevancy": lambda: ResponseRelevancy(strictness=1),   # Groq: one completion per call
               "factual_correctness": FactualCorrectness}
    return [factory[k]() for k in keys]


def build_samples(records: List[dict]):
    from ragas import EvaluationDataset, SingleTurnSample
    return EvaluationDataset(samples=[
        SingleTurnSample(user_input=r["question"], response=strip_citations(r["answer"]),
                         retrieved_contexts=r["contexts"], reference=r["reference"])
        for r in records])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--modes", nargs="+", choices=list(MODE_ARGS), default=["hybrid_rerank"])
    ap.add_argument("--metrics", nargs="+", choices=METRIC_KEYS, default=METRIC_KEYS)
    ap.add_argument("--judge-model", default=None, help="Groq model used as Ragas judge (default: config llm_model)")
    ap.add_argument("--max-workers", type=int, default=2, help="parallel judge calls; keep low on Groq free tier")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, help="only the first N questions (quick trial)")
    ap.add_argument("--sleep", type=float, default=1.5, help="seconds between answer calls")
    ap.add_argument("--name", default="ragas")
    args = ap.parse_args()

    gold_all = load_gold(tickers=args.tickers)
    gold = [g for g in gold_all if g.answerable][: args.limit]
    unanswerable = [g for g in gold_all if not g.answerable]
    if not gold:
        raise SystemExit("No approved answerable gold questions. See evals/README.md.")

    from langchain_groq import ChatGroq
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    from src.agents.rag_agent import RAGAgent
    from src.rag.retriever import load_reranker
    from src.rag.service import FilingService

    base = make_config()
    if not base.groq_api_key:
        raise SystemExit("Set GROQ_API_KEY.")
    base.set_groq_env()

    reranker = load_reranker(base.reranker_model) if "hybrid_rerank" in args.modes else None
    modes = [m for m in args.modes if m != "hybrid_rerank" or reranker]
    if len(modes) < len(args.modes):
        print("WARNING: reranker unavailable; skipping hybrid_rerank.")

    service = FilingService(base, reranker=reranker)
    answerer = ChatGroq(model=base.llm_model, temperature=0, max_retries=6)
    judge = LangchainLLMWrapper(ChatGroq(model=args.judge_model or base.llm_model,
                                         temperature=0, max_retries=6))
    ragas_emb = LangchainEmbeddingsWrapper(service.embeddings) if "answer_relevancy" in args.metrics else None
    run_cfg = RunConfig(timeout=args.timeout, max_retries=6, max_wait=60, max_workers=args.max_workers)
    metrics = build_metrics(args.metrics)

    summary_rows, per_sample, unanswerable_out = [], [], []
    for mode in modes:
        smode, use_rr = MODE_ARGS[mode]
        agent = RAGAgent(service, answerer,
                         dataclasses.replace(base, rag_search_mode=smode, rag_use_reranker=use_rr))
        records, skipped = [], 0
        print(f"\n=== mode: {mode}: answering {len(gold)} questions ===")
        for i, g in enumerate(gold, 1):
            ans = agent.run_with_sources(g.ticker, g.question)
            time.sleep(args.sleep)
            if not ans.available:
                skipped += 1
                print(f"  [{i}/{len(gold)}] {g.id}: no filing available; skipped")
                continue
            records.append({"id": g.id, "type": g.type, "question": g.question, "answer": ans.text,
                            "contexts": ans.contexts, "reference": g.reference_answer})

        print(f"=== mode: {mode}: scoring {len(records)} answers with Ragas ===")
        result = evaluate(dataset=build_samples(records), metrics=metrics, llm=judge,
                          embeddings=ragas_emb, run_config=run_cfg,
                          raise_exceptions=False, show_progress=True)
        df = result.to_pandas()

        row: Dict = {"mode": mode, "n_questions": len(records), "skipped": skipped, "metrics": {}}
        for key in args.metrics:
            col = COLUMN[key]
            vals = [float(v) for v in df[col].tolist() if v == v] if col in df.columns else []
            m, lo, hi = mean_ci(vals)
            row["metrics"][key] = {"mean": m, "ci_low": lo, "ci_high": hi,
                                   "valid": len(vals), "total": len(records)}
        summary_rows.append(row)

        for rec, (_, r) in zip(records, df.iterrows()):
            per_sample.append({"mode": mode, "id": rec["id"], "type": rec["type"],
                               "question": rec["question"], "answer": rec["answer"],
                               "reference": rec["reference"], "n_contexts": len(rec["contexts"]),
                               "scores": {k: (None if r.get(COLUMN[k]) != r.get(COLUMN[k]) else float(r[COLUMN[k]]))
                                          for k in args.metrics if COLUMN[k] in r}})

    if unanswerable and modes:
        smode, use_rr = MODE_ARGS[modes[0]]
        agent = RAGAgent(service, answerer,
                         dataclasses.replace(base, rag_search_mode=smode, rag_use_reranker=use_rr))
        for g in unanswerable:
            ans = agent.run_with_sources(g.ticker, g.question)
            time.sleep(args.sleep)
            unanswerable_out.append({"id": g.id, "question": g.question, "answer": ans.text})

    md = render_markdown(summary_rows, args.metrics, args.judge_model or base.llm_model, base.llm_model)
    jpath, mpath = write_results(args.name, {
        "judge_model": args.judge_model or base.llm_model, "answer_model": base.llm_model,
        "rows": summary_rows, "per_sample": per_sample,
        "unanswerable_answers_for_manual_review": unanswerable_out}, md)
    print(md)
    print(f"Saved: {jpath}\n       {mpath}")
    if unanswerable_out:
        print(f"\n{len(unanswerable_out)} unanswerable question(s) answered; read them in the JSON file: "
              "the correct behaviour is to say the filing does not contain the answer.")


def render_markdown(rows: List[dict], metric_keys: List[str], judge: str, answerer: str) -> str:
    lines = ["# Ragas evaluation", "",
             f"Answer model: `{answerer}`. Judge model: `{judge}`. "
             "Cells: mean [95% bootstrap CI] (scored/total).", "",
             "| retrieval mode | n | " + " | ".join(metric_keys) + " |",
             "|---|---|" + "---|" * len(metric_keys)]
    for r in rows:
        cells = []
        for k in metric_keys:
            m = r["metrics"][k]
            cells.append("n/a" if m["valid"] == 0 else
                         f"{m['mean']:.3f} [{m['ci_low']:.2f}-{m['ci_high']:.2f}] ({m['valid']}/{m['total']})")
        lines.append(f"| {r['mode']} | {r['n_questions']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
