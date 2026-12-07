"""
Retrieval evaluation: does the right passage come back? (no LLM, no judge)

    python -m evals.run_retrieval_eval                          # production settings, all 4 modes
    python -m evals.run_retrieval_eval --chunk-sizes 500 1000 1500
    python -m evals.run_retrieval_eval --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-base-en-v1.5

Each question is searched exactly as the app does for a free-form question
(the question text is the query). Modes:
    dense          vector search only
    bm25           keyword search only
    hybrid         dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank  hybrid + cross-encoder reranker (the production setting)

Metrics (per question, then averaged with a 95% bootstrap CI):
    hit@k              any of the top-k chunks contains the gold evidence
    MRR                1 / rank of the first such chunk
    evidence_recall@k  share of gold evidence strings found in the top-k
    section_hit@k      any top-k chunk is from the right 10-K item

Questions whose evidence is split across a chunk boundary in a given setting
cannot be matched by ANY retriever; they are excluded for that setting and
counted in the "unmatchable" column so the exclusion is visible.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
from pathlib import Path
from typing import Dict, List

from evals.common import (GoldItem, load_gold, make_config, mean_ci, seed_eval_cache,
                          slug, write_results)
from evals.metrics import evidence_matches, score_query

ALL_MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]
MODE_ARGS = {                                   # name -> (search mode, use reranker)
    "dense": ("dense", False), "bm25": ("bm25", False),
    "hybrid": ("hybrid", False), "hybrid_rerank": ("hybrid", True),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", help="default: every ticker in the gold set")
    ap.add_argument("--models", nargs="+", help="embedding models (default: config)")
    ap.add_argument("--chunk-sizes", nargs="+", type=int, help="default: config")
    ap.add_argument("--overlap", type=int, help="default: config")
    ap.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    ap.add_argument("--name", default="retrieval")
    args = ap.parse_args()

    base = make_config()
    gold = load_gold(tickers=args.tickers, answerable_only=True)
    if not gold:
        raise SystemExit("No approved answerable gold questions. See evals/README.md.")
    tickers = sorted({g.ticker for g in gold})
    models  = args.models or [base.embedding_model]
    sizes   = args.chunk_sizes or [base.chunk_size]
    overlap = args.overlap if args.overlap is not None else base.chunk_overlap
    ks, kmax = sorted(args.ks), max(args.ks)
    if kmax > base.rag_rerank_candidates:
        raise SystemExit(f"max k ({kmax}) exceeds rag_rerank_candidates ({base.rag_rerank_candidates}).")

    from src.rag.embedder import SentenceTransformerEmbeddings
    from src.rag.retriever import load_reranker
    from src.rag.service import FilingService

    reranker = load_reranker(base.reranker_model) if "hybrid_rerank" in args.modes else None
    modes = [m for m in args.modes if m != "hybrid_rerank" or reranker]
    if "hybrid_rerank" in args.modes and not reranker:
        print("WARNING: reranker unavailable; skipping hybrid_rerank.")

    rows: List[dict] = []
    per_question: List[dict] = []
    main_cache = Path(base.filings_cache_dir)

    for model in models:
        embeddings = SentenceTransformerEmbeddings(model)
        for size in sizes:
            setting = f"{slug(model)}__cs{size}_ov{overlap}"
            cfg = dataclasses.replace(
                base, embedding_model=model, chunk_size=size, chunk_overlap=overlap,
                filings_cache_dir=str(main_cache.parent / ".finsight_eval_cache" / setting))
            service = FilingService(cfg, embeddings=embeddings, reranker=reranker)

            # per mode -> list of per-question metric dicts
            scores: Dict[str, List[dict]] = collections.defaultdict(list)
            unmatchable = 0
            for ticker in tickers:
                seed_eval_cache(main_cache, Path(cfg.filings_cache_dir), ticker)
                index = service.get(ticker)
                chunk_texts = [d.page_content for d in index.docs]
                for g in (x for x in gold if x.ticker == ticker):
                    if not any(evidence_matches(t, g.evidence) for t in chunk_texts):
                        unmatchable += 1
                        continue
                    for mode in modes:
                        smode, use_rr = MODE_ARGS[mode]
                        hits = index.retriever.search(g.question, k=kmax, mode=smode, rerank=use_rr)
                        sc = score_query([h.page_content for h in hits],
                                         [h.metadata["item"] for h in hits],
                                         g.evidence, g.item, ks)
                        scores[mode].append({"id": g.id, "type": g.type, **sc})
                        per_question.append({
                            "model": model, "chunk_size": size, "mode": mode, "id": g.id,
                            "retrieved": [{"chunk_id": h.metadata["chunk_id"], "item": h.metadata["item"],
                                           "page": h.metadata.get("page"),
                                           "relevant": bool(evidence_matches(h.page_content, g.evidence))}
                                          for h in hits],
                            **sc})

            for mode in modes:
                recs = scores[mode]
                row = {"model": model, "chunk_size": size, "overlap": overlap, "mode": mode,
                       "n_questions": len(recs), "unmatchable": unmatchable, "metrics": {}, "by_type": {}}
                for key in recs[0] if recs else []:
                    if key in ("id", "type"):
                        continue
                    vals = [r[key] for r in recs if r[key] == r[key]]      # drop NaN
                    row["metrics"][key] = dict(zip(("mean", "ci_low", "ci_high"), mean_ci(vals)))
                for ty in sorted({r["type"] for r in recs}):
                    sub = [r for r in recs if r["type"] == ty]
                    row["by_type"][ty] = {"n": len(sub),
                                          f"hit@{ks[min(2, len(ks)-1)]}":
                                          sum(r[f"hit@{ks[min(2, len(ks)-1)]}"] for r in sub) / len(sub)}
                rows.append(row)

    md = render_markdown(rows, ks, tickers, len(gold))
    jpath, mpath = write_results(args.name, {
        "tickers": tickers, "n_gold_answerable": len(gold), "ks": ks,
        "rows": rows, "per_question": per_question}, md)
    print(md)
    print(f"\nSaved: {jpath}\n       {mpath}")


def _fmt(m: dict) -> str:
    return f"{m['mean']:.3f} [{m['ci_low']:.2f}-{m['ci_high']:.2f}]"


def render_markdown(rows: List[dict], ks: List[int], tickers: List[str], n_gold: int) -> str:
    k_main = ks[min(2, len(ks) - 1)]                       # headline k (5 by default)
    lines = [f"# Retrieval evaluation", "",
             f"Tickers: {', '.join(tickers)}. Answerable gold questions: {n_gold}. "
             f"Cells are mean [95% bootstrap CI].", "",
             f"| embedding model | chunk | mode | n | unmatchable | hit@1 | hit@{k_main} | MRR | "
             f"evidence_recall@{k_main} | section_hit@{k_main} |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["metrics"]
        if not m:
            continue
        lines.append(
            f"| {r['model'].split('/')[-1]} | {r['chunk_size']} | {r['mode']} | {r['n_questions']} | "
            f"{r['unmatchable']} | {_fmt(m['hit@1'])} | {_fmt(m[f'hit@{k_main}'])} | {_fmt(m['mrr'])} | "
            f"{_fmt(m[f'evidence_recall@{k_main}'])} | {_fmt(m[f'section_hit@{k_main}'])} |")
    types = sorted({t for r in rows for t in r["by_type"]})
    if types:
        lines += ["", f"## hit@{k_main} by question type", "",
                  "| embedding model | chunk | mode | " + " | ".join(types) + " |",
                  "|---|---|---|" + "---|" * len(types)]
        for r in rows:
            cells = [f"{r['by_type'][t][f'hit@{k_main}']:.2f} (n={r['by_type'][t]['n']})"
                     if t in r["by_type"] else "-" for t in types]
            lines.append(f"| {r['model'].split('/')[-1]} | {r['chunk_size']} | {r['mode']} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
