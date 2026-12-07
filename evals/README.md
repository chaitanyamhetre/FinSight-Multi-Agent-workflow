# FinSight evaluation harness

Everything here runs on **real filings** and **gold questions you approve**.
No script generates results, and nothing is pre-filled: the numbers you get are the numbers
FinSight earns.

| Script | Measures | Needs |
|---|---|---|
| `draft_questions.py` | drafts candidate questions from real 10-K passages for you to review | Groq key, EDGAR, models |
| `find_evidence.py` | finds exact text in a filing to use as evidence | cached filing |
| `validate_gold.py` | checks your gold file against the real filings | cached filing |
| `run_retrieval_eval.py` | hit@k, MRR, evidence recall, section hit: dense vs BM25 vs hybrid vs hybrid+rerank, chunk size, embedding model | models only (no LLM) |
| `run_ragas_eval.py` | Ragas: faithfulness, context precision/recall, answer relevancy, factual correctness | Groq key, models |
| `run_pipeline_eval.py` | latency, tokens, critic loop, failures, number grounding, citation validity; variants `full` / `no_critic_loop` / `no_rag` | Groq key, EDGAR |
| `run_router_eval.py` | router accuracy, over/under-routing | Groq key, your labels |

## What I need from you

### 1. Setup (once)
```bash
pip install -r requirements-eval.txt
export GROQ_API_KEY="gsk_..."
export SEC_USER_AGENT="Your Name you@example.com"
```

### 2. Pick 3-4 companies and ingest them
Choose companies that differ (for example different sectors and sizes) so the parser and
retriever are tested on different 10-K layouts. Then, for each:
```bash
python cli.py --ingest <TICKER>
```
Check the output: you should see sections such as Item 1, 1A, 7, 8 with sensible chunk counts, and the
sample retrievals should look relevant. **If a ticker shows only "FULL" or is missing Item 1A / 7,
send me that output**; it means the parser needs work for that layout.

### 3. Draft questions
```bash
python -m evals.draft_questions --tickers <T1> <T2> <T3> --per-ticker 25
```
This writes `evals/drafts/<TICKER>.jsonl`. Drafts are never used by the evaluations.

### 4. Review and approve (the important part, about 1-2 hours)
For every draft, read the evidence in the filing and decide:
- **Is the answer correct?** Fix `reference_answer` using the filing, not memory.
- **Is the question good?** It must make sense alone and have one clear answer in the filing. Reword it
  in your own words: drafts tend to copy the passage's phrasing, which makes keyword search look better
  than it is.
- Fix `type` (`factual_number`, `factual_text`, `risk`, `strategy`, `multi_section`, `unanswerable`)
  and `item` (the 10-K item holding the evidence, e.g. `"1A"`, `"7"`).
- Delete the line if it is not worth keeping.

Then **write at least 8-10 of your own harder questions** (paraphrased, numbers inside tables, answers spread
across two paragraphs, a question that needs two sections) and **3-5 `unanswerable` questions** (things the
10-K does not say; a good system answers that it cannot find it).

Use `find_evidence.py` to get exact evidence text:
```bash
python -m evals.find_evidence <TICKER> "words from the passage" --item 7
```

Approved questions go in `evals/gold/<TICKER>.jsonl`, one JSON object per line, `"status": "approved"`:
```json
{"id": "<ticker>-001", "ticker": "<TICKER>", "status": "approved", "type": "<type>",
 "item": "<10-K item>", "question": "<standalone question>",
 "reference_answer": "<answer, figures exactly as in the filing>",
 "evidence": ["<verbatim 30-160 character stretch from the filing>"], "notes": ""}
```
For `unanswerable`: `"evidence": []`, `"item": ""`, and a `reference_answer` such as
"The filing does not state this."

Aim for **at least 30 answerable approved questions in total** (10+ per company). With fewer, the
confidence intervals in the reports are too wide to conclude anything.

### 5. Validate
```bash
python -m evals.validate_gold
```
Fix every ERROR (typically an evidence string that is not exactly in the filing).

### 6. Label router questions (about 20 minutes)
Create `evals/router_gold.jsonl`, 15-25 lines, in your own words:
```json
{"id": "r001", "ticker": "<TICKER>", "question": "<a question a user might ask>",
 "expected": {"news": false, "rag": true, "analyst": false}}
```
`expected` is the *minimum* set of agents that can answer well: `news` = recent events or sentiment,
`rag` = the 10-K (business, risks, history), `analyst` = live price and ratios. Include some questions
that need one agent, some that need two, and some that need all three.

### 7. Run the evaluations
Start small to catch problems cheaply, then run the full set:
```bash
python -m evals.run_retrieval_eval                                   # production settings
python -m evals.run_retrieval_eval --chunk-sizes 500 1000 1500       # ablation
python -m evals.run_retrieval_eval --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-base-en-v1.5

python -m evals.run_ragas_eval --limit 5                             # quick trial
python -m evals.run_ragas_eval --modes dense hybrid hybrid_rerank

python -m evals.run_pipeline_eval --tickers <T1> <T2> <T3> --variants full no_critic_loop no_rag
python -m evals.run_router_eval
```
Notes: each new chunk size or embedding model re-embeds each filing (minutes on CPU). Groq's free tier
rate-limits; the scripts retry and pause, and `--sleep` / `--max-workers` let you slow them down. If Ragas
shows many unscored samples (the `(valid/total)` column), rerun with a lower `--max-workers`.

### 8. Send me
- the output of `cli.py --ingest` for each ticker,
- the output of `validate_gold`,
- everything new in `evals/results/` (`.md` and `.json` files; the pipeline run also writes memos to
  `evals/results/pipeline_reports/`),
- anything that crashed, with the traceback.

Then I'll analyse failures question by question (the retrieval JSON lists what was retrieved for each
question), tune what the data points to, fix parser problems on any real filing layout that broke, and
write the results into the README. I won't invent or smooth numbers: if a change doesn't help, the
README will say so.

## Reading the results
- **Retrieval metrics** are objective: a chunk counts as relevant only if it contains your evidence
  text. `unmatchable` counts questions whose evidence is split by a chunk boundary in that setting.
- **Ragas scores** come from an LLM judge. Use them to compare configurations on the same questions;
  spot-check low scores by hand.
- **`ungrounded_numbers`** in the pipeline eval is a heuristic. Compare variants; do not quote it as an
  error rate.
- Results cover only the companies and questions you chose. Say so when you report them.
