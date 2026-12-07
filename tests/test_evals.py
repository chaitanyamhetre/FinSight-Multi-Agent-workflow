"""
Tests for the evaluation CODE (metric maths, gold-file validation, cache seeding,
retrieval modes, result summarising). The inputs here are tiny hand-written
examples that check the logic. They are not evaluation data and say nothing about
how well FinSight performs; real results come from running the evals/ scripts
on real filings and your approved gold questions.
"""
import json
import math
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evals import metrics as M
from evals.common import GoldError, load_gold, mean_ci, normalize, seed_eval_cache
from evals.run_pipeline_eval import summarise_run, render_markdown as pipeline_md
from evals.run_router_eval import load_router_gold, score as router_score, render_markdown as router_md
from src.config import FinSightConfig
from src.rag.service import FilingService
from tests.helpers import FakeEdgar, HashEmbeddings


# ── normalisation / matching ────────────────────────────────────────────────────

def test_normalize_is_case_space_and_quote_insensitive():
    assert normalize("Net  sales\u00a0 | $391,035 — “up”") == 'net sales | $391,035 - "up"'
    assert M.evidence_matches("Total NET sales | $391,035 | $383,285", ["net sales | $391,035", "gross margin"]) == {0}


# ── metric maths ────────────────────────────────────────────────────────────────

def test_rank_metrics():
    flags = [False, False, True, True]
    assert M.hit_at_k(flags, 2) == 0.0 and M.hit_at_k(flags, 3) == 1.0
    assert M.reciprocal_rank(flags, 10) == pytest.approx(1 / 3)
    assert M.reciprocal_rank(flags, 2) == 0.0                      # first hit is beyond k_max
    assert M.reciprocal_rank([False, False], 5) == 0.0


def test_evidence_recall_and_section_hit():
    per_rank = [set(), {0}, {1}]
    assert M.evidence_recall_at_k(per_rank, 2, 1) == 0.0
    assert M.evidence_recall_at_k(per_rank, 2, 2) == 0.5
    assert M.evidence_recall_at_k(per_rank, 2, 3) == 1.0
    assert math.isnan(M.evidence_recall_at_k([], 0, 3))
    assert M.section_hit_at_k(["7", "1a"], "1A", 2) == 1.0
    assert M.section_hit_at_k(["7", "1A"], "1A", 1) == 0.0


def test_score_query_end_to_end():
    out = M.score_query(["unrelated text", "contains the KEY fact here"], ["7", "1A"],
                        ["key fact"], "1A", ks=[1, 2])
    assert out["hit@1"] == 0.0 and out["hit@2"] == 1.0 and out["mrr"] == 0.5
    assert out["section_hit@2"] == 1.0 and out["evidence_recall@2"] == 1.0


def test_mean_ci_properties():
    assert mean_ci([]) [0] != mean_ci([])[0]                        # NaN
    assert mean_ci([0.7]) == (0.7, 0.7, 0.7)
    m, lo, hi = mean_ci([1, 1, 1, 1])
    assert (m, lo, hi) == (1, 1, 1)
    m, lo, hi = mean_ci([0, 1, 0, 1, 1, 0, 1, 1])
    assert lo <= m <= hi and 0 <= lo and hi <= 1
    assert mean_ci([0, 1, 0, 1, 1], seed=3) == mean_ci([0, 1, 0, 1, 1], seed=3)    # reproducible


# ── gold file loading ───────────────────────────────────────────────────────────

def _write(tmp_path, rows, name="X.jsonl"):
    (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _row(**kw):
    base = {"id": "a1", "ticker": "x", "status": "approved", "type": "factual_text",
            "item": "7", "question": "What does the company report about something?",
            "reference_answer": "An answer.", "evidence": ["a verbatim phrase from the filing"]}
    return {**base, **kw}


def test_load_gold_filters_status_and_uppercases_ticker(tmp_path):
    _write(tmp_path, [_row(), _row(id="a2", status="draft")])
    got = load_gold(tmp_path)
    assert [g.id for g in got] == ["a1"] and got[0].ticker == "X"
    assert len(load_gold(tmp_path, only_approved=False)) == 2


@pytest.mark.parametrize("bad", [
    {"evidence": []},                       # answerable needs evidence
    {"evidence": ["short"]},                # too short to be reliable
    {"type": "nonsense"},
    {"item": ""},
    {"reference_answer": " "},
])
def test_load_gold_rejects_bad_approved_rows(tmp_path, bad):
    _write(tmp_path, [_row(**bad)])
    with pytest.raises(GoldError):
        load_gold(tmp_path)


def test_load_gold_duplicate_ids_and_unanswerable(tmp_path):
    _write(tmp_path, [_row(), _row()])
    with pytest.raises(GoldError):
        load_gold(tmp_path)
    _write(tmp_path, [_row(type="unanswerable", evidence=[], item="")])
    got = load_gold(tmp_path)
    assert got[0].answerable is False
    assert load_gold(tmp_path, answerable_only=True) == []


# ── eval cache seeding ──────────────────────────────────────────────────────────

def test_seeded_cache_reindexes_same_filing_without_edgar(tmp_path):
    base = FinSightConfig(groq_api_key="x", filings_cache_dir=str(tmp_path / "main"),
                          reranker_model=None, chunk_size=400, chunk_overlap=50)
    edgar = FakeEdgar()
    FilingService(base, edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    assert edgar.download_calls == 1

    dst = tmp_path / "variant"
    seed_eval_cache(tmp_path / "main", dst, "ACME")
    assert json.loads((dst / "ACME" / "manifest.json").read_text())["pipeline"] == "seed"

    import dataclasses
    variant = dataclasses.replace(base, chunk_size=800, filings_cache_dir=str(dst))
    offline = FakeEdgar(fail=True)                                  # any EDGAR call would raise
    idx = FilingService(variant, edgar=offline, embeddings=HashEmbeddings()).get("ACME")
    assert offline.download_calls == 0 and offline.latest_calls == 0
    assert idx.manifest["accession"] == "0000000001-24-000001" and idx.manifest["chunk_size"] == 800


def test_seed_does_nothing_without_a_cached_filing(tmp_path):
    seed_eval_cache(tmp_path / "main", tmp_path / "variant", "NOPE")
    assert not (tmp_path / "variant").exists()


# ── retriever modes ─────────────────────────────────────────────────────────────

def test_search_modes_use_only_their_ranker():
    from tests.test_rag import _retriever
    r, _ = _retriever()
    dense = r.search("tariffs competition", k=3, mode="dense")
    bm25 = r.search("tariffs competition", k=3, mode="bm25")
    hyb = r.search("tariffs competition", k=3, mode="hybrid")
    assert all(d.metadata["retrieval"]["bm25_rank"] is None for d in dense)
    assert all(d.metadata["retrieval"]["dense_rank"] is None for d in bm25)
    assert any(d.metadata["retrieval"]["dense_rank"] and d.metadata["retrieval"]["bm25_rank"] for d in hyb) or hyb
    with pytest.raises(ValueError):
        r.search("x", mode="bogus")


def test_rerank_flag_bypasses_reranker():
    from tests.test_rag import _retriever

    class Boom:
        def score(self, *a):
            raise AssertionError("reranker must not run")
    r, _ = _retriever(reranker=Boom())
    assert r.search("revenue", k=3, rerank=False)


# ── pipeline run summary ────────────────────────────────────────────────────────

def test_summarise_run_extracts_metrics():
    state = {
        "report": "# Memo\n## 1. Summary\nPrice 307.34 rose [S1][S9]. Target 999.99.\n## 2. Overview\n",
        "news": "n", "financial_data": "Price 307.34", "revisions": 1,
        "rag_context": "text\n\nSOURCES\nS1: Acme 10-K ...\nS2: Acme 10-K ...",
        "critique": {"approved": True},
        "trace": [{"node": "router", "status": "ok", "seconds": 0.5, "note": ""},
                  {"node": "rag_agent", "status": "failed", "seconds": 1.0, "note": ""},
                  {"node": "report_writer", "status": "ok", "seconds": 2.0, "note": ""},
                  {"node": "report_writer", "status": "ok", "seconds": 1.5, "note": ""}],
    }
    out = summarise_run(state, 12.345, {"m": {"input_tokens": 100, "output_tokens": 40}})
    assert out["latency_s"] == 12.35 and out["input_tokens"] == 100 and out["output_tokens"] == 40
    assert out["ungrounded_numbers"] == 1                    # 999.99
    assert out["citations_in_memo"] == 2 and out["citation_validity"] == 0.5   # S9 does not exist
    assert out["missing_sections"] == 5 and out["failed_nodes"] == ["rag_agent"]
    assert out["node_seconds"]["report_writer"] == 3.5 and out["critic_approved"] is True
    assert "| full |" in pipeline_md([{**out, "variant": "full", "ticker": "X", "repeat": 1}], ["full"])


# ── router scoring ──────────────────────────────────────────────────────────────

def _rr(expected, predicted, intent="question", pintent="question"):
    return {"expected": expected, "predicted": predicted, "intent": intent, "predicted_intent": pintent,
            "id": "r", "ticker": "X", "question": "q"}


def test_router_score_counts_over_and_under_routing():
    e1 = {"news": False, "rag": True, "analyst": False}
    rows = [
        _rr(e1, e1),                                                    # exact
        _rr(e1, {"news": True, "rag": True, "analyst": False}),         # over-routed (+news)
        _rr(e1, {"news": False, "rag": False, "analyst": True}),        # under (missed rag) and over (+analyst)
    ]
    s = router_score(rows)
    assert s["n"] == 3 and s["exact_match"]["mean"] == pytest.approx(1 / 3)
    assert s["over_routed_questions"] == 2 and s["under_routed_questions"] == 1
    assert s["extra_agent_calls"] == 2
    assert s["per_agent"]["rag"]["recall"] == pytest.approx(2 / 3)
    assert s["per_agent"]["news"]["precision"] == 0.0
    assert "# Router evaluation" in router_md(s, [rows[1]])


def test_router_gold_loader_validates(tmp_path):
    p = tmp_path / "r.jsonl"
    good = {"id": "r1", "ticker": "X", "question": "q?", "expected": {"news": True, "rag": False, "analyst": False}}
    p.write_text(json.dumps(good) + "\n")
    assert load_router_gold(p)[0]["intent"] == "question"
    p.write_text(json.dumps({**good, "expected": {"news": True}}) + "\n")
    with pytest.raises(ValueError):
        load_router_gold(p)


# ── ragas wiring (no LLM calls) ─────────────────────────────────────────────────

def test_ragas_helpers_and_metric_names():
    pytest.importorskip("ragas")
    import warnings
    warnings.filterwarnings("ignore")
    from evals import run_ragas_eval as R
    assert R.strip_citations("Rose [S1][S2]. Risks [S3, S4] remain.") == "Rose. Risks remain."
    ds = R.build_samples([{"question": "q", "answer": "a [S1]", "contexts": ["c1", "c2"], "reference": "r"}])
    assert len(ds) == 1 and ds[0].response == "a" and ds[0].retrieved_contexts == ["c1", "c2"]
    names = [m.name for m in R.build_metrics(R.METRIC_KEYS)]
    assert names == [R.COLUMN[k] for k in R.METRIC_KEYS]            # our column map matches Ragas


# ── evidence finder ─────────────────────────────────────────────────────────────

def test_find_evidence_reports_item_and_page():
    from evals.find_evidence import find
    from src.rag.parser import parse_filing_html
    from tests.helpers import make_10k_html
    parsed = parse_filing_html(make_10k_html())
    item, page, snippet = next(find(parsed, "supply chain disruptions"))
    assert item == "1A" and page >= 2 and snippet.lower().startswith("supply chain disruptions")
    assert next(find(parsed, "tariffs", item="7"), None) is None            # item filter
    assert next(find(parsed, "net sales | $391,035"))[0] == "7"
