"""
Draft candidate gold questions from REAL 10-K passages, for a human to review.

    python -m evals.draft_questions --tickers AAPL MSFT --per-ticker 25

For each sampled passage an LLM proposes one question, a short answer and an
EVIDENCE string. The evidence must appear VERBATIM in the passage (checked here;
anything that fails is discarded), so drafts cannot invent facts about the filing.

Drafts are written to evals/drafts/<TICKER>.jsonl with status "draft" and are
NEVER used by the evaluations. You review them, fix wording, add answers you
trust, and move approved lines into evals/gold/<TICKER>.jsonl with
"status": "approved".

Known bias to correct by hand: LLM-written questions tend to reuse the passage's
own words, which flatters keyword search (BM25). Reword them, and write some
harder ones yourself (paraphrased, multi-section, answers spread over two paragraphs).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from typing import List

from pydantic import BaseModel, Field

from evals.common import DRAFTS_DIR, make_config, normalize
from src.rag.service import FilingService

SAMPLE_ITEMS = ["7", "1A", "1", "8"]          # round-robin so drafts cover several sections
MIN_BODY_CHARS = 500

PROMPT = """
You are writing evaluation questions for a retrieval system over a company's 10-K.
Read the PASSAGE and write ONE question that can be answered ONLY from it.

Rules:
- The question must stand alone: name the company ({company}); never say "the passage" or "the text".
- Paraphrase. Do NOT copy distinctive phrases from the passage into the question.
- "evidence" must be a VERBATIM substring of the passage, 30-160 characters, containing the
  key fact. Copy it exactly, including numbers and punctuation.
- "answer" is concise and uses figures exactly as written in the passage.
- If the passage has no specific, self-contained fact worth asking about, set skip=true.

PASSAGE (from {section}):
{passage}
""".strip()


class Draft(BaseModel):
    skip: bool = Field(default=False, description="True if no good question exists for this passage.")
    question: str = ""
    answer:   str = ""
    evidence: str = ""


def guess_type(item: str, evidence: str) -> str:
    if item == "1A":
        return "risk"
    if any(ch.isdigit() for ch in evidence):
        return "factual_number"
    return "factual_text"


def sample_chunks(docs, n: int, seed: int):
    rng = random.Random(seed)
    by_item = {it: [d for d in docs if d.metadata["item"] == it
                    and len(d.page_content.split("\n", 1)[-1]) >= MIN_BODY_CHARS]
               for it in SAMPLE_ITEMS}
    for lst in by_item.values():
        rng.shuffle(lst)
    order, i = [], 0
    while len(order) < n * 4 and any(by_item.values()):      # oversample: many get skipped
        it = SAMPLE_ITEMS[i % len(SAMPLE_ITEMS)]
        if by_item[it]:
            order.append(by_item[it].pop())
        i += 1
    return order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--per-ticker", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="Groq model (default: config llm_model)")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between LLM calls (rate limits)")
    ap.add_argument("--force", action="store_true", help="overwrite existing draft files")
    args = ap.parse_args()

    from langchain_groq import ChatGroq
    cfg = make_config()
    if not cfg.groq_api_key:
        raise SystemExit("Set GROQ_API_KEY.")
    cfg.set_groq_env()
    llm = ChatGroq(model=args.model or cfg.llm_model, temperature=0.3, max_retries=6) \
        .with_structured_output(Draft)
    service = FilingService(cfg)
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)

    for ticker in [t.upper() for t in args.tickers]:
        out_path = DRAFTS_DIR / f"{ticker}.jsonl"
        if out_path.exists() and not args.force:
            print(f"{out_path} exists; use --force to overwrite. Skipping {ticker}.")
            continue
        index = service.get(ticker)
        rows: List[dict] = []
        tried = rejected = 0
        for chunk in sample_chunks(index.docs, args.per_ticker, args.seed):
            if len(rows) >= args.per_ticker:
                break
            body = chunk.page_content.split("\n", 1)[-1]
            tried += 1
            try:
                d: Draft = llm.invoke(PROMPT.format(
                    company=index.company,
                    section=f"Item {chunk.metadata['item']}: {chunk.metadata['section_title']}",
                    passage=body))
            except Exception as e:                       # rate limit / parse failure: move on
                print(f"  LLM error ({type(e).__name__}): {str(e)[:400]}")
                time.sleep(args.sleep * 3)
                continue
            time.sleep(args.sleep)
            if d.skip or not d.question.strip():
                continue
            ev = d.evidence.strip()
            if not (20 <= len(ev) <= 220) or normalize(ev) not in normalize(body):
                rejected += 1                            # evidence not verbatim: discard
                continue
            rows.append({
                "id": f"{ticker.lower()}-d{len(rows) + 1:03d}",
                "ticker": ticker,
                "status": "draft",
                "type": guess_type(chunk.metadata["item"], ev),
                "item": chunk.metadata["item"],
                "question": d.question.strip(),
                "reference_answer": d.answer.strip(),
                "evidence": [ev],
                "notes": "",
                "source_chunk_id": chunk.metadata["chunk_id"],
            })
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"{ticker}: {len(rows)} drafts written to {out_path} "
              f"({tried} passages tried, {rejected} rejected for non-verbatim evidence)")


if __name__ == "__main__":
    main()
