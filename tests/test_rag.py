"""
Offline tests for the EDGAR -> parse -> chunk -> hybrid retrieval -> cited answer path.

No network, no model downloads: EDGAR is faked and embeddings are a hashing
stand-in. These verify the PLUMBING (section detection, page mapping, caching,
fusion, filtering, citations). They say nothing about retrieval QUALITY with the
real BGE models; that needs the evals.
"""
import json
import pathlib
import sys

import pytest
from langchain_community.vectorstores import FAISS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.agents.rag_agent import MEMO_TOPICS, RAGAgent
from src.config import FinSightConfig
from src.rag.chunker import chunk_filing
from src.rag.edgar import EdgarClient, FilingNotFound
from src.rag.parser import parse_filing_html
from src.rag.retriever import HybridRetriever, rrf_fuse
from src.rag.service import FilingService
from tests.helpers import FakeEdgar, HashEmbeddings, make_10k_html, make_ref


def cfg(tmp_path, **kw):
    return FinSightConfig(groq_api_key="x", filings_cache_dir=str(tmp_path / "cache"),
                          reranker_model=None, **kw)


# ── parser ──────────────────────────────────────────────────────────────────────

def test_parser_finds_sections_and_ignores_toc():
    p = parse_filing_html(make_10k_html())
    items = [s.item for s in p.sections]
    assert items == ["1", "1A", "1B", "7", "8", "15"]          # each once, document order
    sec = {s.item: p.section_text(s) for s in p.sections}
    assert "smartphones" in sec["1"] and "tariffs" not in sec["1"]
    assert "tariffs" in sec["1A"] and "smartphones" not in sec["1A"]
    assert len(sec["1A"]) > 500                                  # not the 1-line TOC entry


def test_parser_cleaning_and_tables():
    p = parse_filing_html(make_10k_html())
    assert "HIDDEN XBRL JUNK" not in p.text
    assert "Table of Contents" not in p.text
    assert "Net sales | $391,035 | $383,285" in p.text           # "$" cells merged
    sec7 = p.section_text(next(s for s in p.sections if s.item == "7"))
    assert "Item 1A of this report discusses" in sec7            # cross-reference is not a heading


def test_parser_page_numbers_increase():
    p = parse_filing_html(make_10k_html())
    pages = {s.item: p.page_at(s.start) for s in p.sections}
    assert pages["1"] < pages["1A"] < pages["7"] < pages["8"]
    assert pages["1"] >= 2                                       # cover/TOC is page 1


def test_parser_falls_back_to_full_document():
    p = parse_filing_html("<html><body>" + "<p>just a long paragraph of prose. </p>" * 50 + "</body></html>")
    assert [s.item for s in p.sections] == ["FULL"]


# ── chunker ─────────────────────────────────────────────────────────────────────

def test_chunks_stay_inside_sections_and_carry_metadata():
    p = parse_filing_html(make_10k_html())
    docs = chunk_filing(p, make_ref(), chunk_size=400, chunk_overlap=50)
    assert docs and all(d.metadata["item"] != "15" for d in docs)           # exhibits skipped
    for d in docs:
        m = d.metadata
        assert d.page_content.startswith(f"Acme Corp | 10-K FY2024 | ")
        assert m["page"] == p.page_at(m["char_start"])
        assert m["source_url"].endswith("acme-20240928.htm") and m["fiscal_year"] == "2024"
        if m["item"] == "1A":
            assert "smartphones" not in d.page_content
        if m["item"] == "1":
            assert "tariffs" not in d.page_content
    assert len({d.metadata["chunk_id"] for d in docs}) == len(docs)


def test_pages_are_none_when_filing_has_no_page_breaks():
    html = make_10k_html().replace('<div style="page-break-after:always"></div>', "")
    p = parse_filing_html(html)
    assert not p.has_pages
    docs = chunk_filing(p, make_ref(), chunk_size=400, chunk_overlap=50)
    assert docs and all(d.metadata["page"] is None for d in docs)


# ── EDGAR client ────────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, payload=None, status=200, text=""):
        self._p, self.status_code, self.text = payload, status, text
        self.content = text.encode()

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Session:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        r = self.routes[url]
        return r.pop(0) if isinstance(r, list) else r


TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
           "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire Hathaway"}}
SUBS = {"name": "Apple Inc.", "filings": {"recent": {
    "form": ["10-Q", "10-K/A", "10-K", "10-K"],
    "accessionNumber": ["a-q", "a-amend", "0000320193-24-000123", "0000320193-23-000106"],
    "filingDate": ["2025-02-01", "2024-12-01", "2024-11-01", "2023-11-03"],
    "reportDate": ["2024-12-28", "2024-09-28", "2024-09-28", "2023-09-30"],
    "primaryDocument": ["q.htm", "amend.htm", "aapl-20240928.htm", "aapl-20230930.htm"]}}}


def _client(extra=None):
    routes = {EdgarClient.TICKERS_URL: _Resp(TICKERS),
              EdgarClient.SUBMISSIONS_URL.format(cik=320193): _Resp(SUBS), **(extra or {})}
    s = _Session(routes)
    return EdgarClient("Test User test@example.com", session=s, min_interval=0), s


def test_edgar_picks_latest_original_10k_and_builds_url():
    c, s = _client()
    ref = c.latest_10k("aapl")
    assert (ref.accession, ref.filing_date, ref.fiscal_year) == ("0000320193-24-000123", "2024-11-01", "2024")
    assert ref.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
    assert all(h["User-Agent"] == "Test User test@example.com" for _, h in s.calls)
    assert any("CIK0000320193.json" in u for u, _ in s.calls)    # zero-padded CIK


def test_edgar_ticker_normalisation_unknown_and_missing_10k():
    c, _ = _client()
    assert c.resolve_ticker("BRK.B")[0] == 1067983
    with pytest.raises(FilingNotFound):
        c.resolve_ticker("NOPE")
    no10k = {**SUBS, "filings": {"recent": {**SUBS["filings"]["recent"], "form": ["10-Q"] * 4}}}
    c2, _ = _client({EdgarClient.SUBMISSIONS_URL.format(cik=320193): _Resp(no10k)})
    with pytest.raises(FilingNotFound):
        c2.latest_10k("AAPL")


def test_edgar_requires_contact_user_agent():
    with pytest.raises(ValueError):
        EdgarClient("")
    with pytest.raises(ValueError):
        EdgarClient("no-email-here")


def test_edgar_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr("src.rag.edgar.time.sleep", lambda *_: None)
    url = EdgarClient.SUBMISSIONS_URL.format(cik=320193)
    c, s = _client({url: [_Resp(status=429), _Resp(SUBS)]})
    assert c.latest_10k("AAPL").accession == "0000320193-24-000123"
    assert len([u for u, _ in s.calls if "CIK0000320193" in u]) == 2


def test_edgar_download_404_is_filing_not_found():
    c, _ = _client()
    ref = c.latest_10k("AAPL")
    c.session.routes[ref.url] = _Resp(status=404)
    with pytest.raises(FilingNotFound):
        c.download(ref)


# ── retriever ───────────────────────────────────────────────────────────────────

def _retriever(reranker=None):
    p = parse_filing_html(make_10k_html())
    docs = chunk_filing(p, make_ref(), chunk_size=400, chunk_overlap=50)
    vs = FAISS.from_documents(docs, HashEmbeddings())
    return HybridRetriever(docs, vs, reranker=reranker, dense_k=10, bm25_k=10, rerank_candidates=8), docs


def test_rrf_prefers_items_found_by_both_rankers():
    fused = dict(rrf_fuse([["a", "b", "c"], ["c", "d", "a"]]))
    assert fused["a"] > fused["b"] and fused["c"] > fused["d"]


def test_search_section_filter_and_widening():
    r, _ = _retriever()
    assert {d.metadata["item"] for d in r.search("tariffs competition", k=5, sections=["1A"])} == {"1A"}
    assert r.search("tariffs", k=3, sections=["99"])                 # empty filter widens, not empty
    top = r.search("share repurchases operating activities", k=1)[0]
    assert top.metadata["item"] == "7"
    assert top.metadata["retrieval"]["rrf"] > 0


def test_reranker_reorders_and_limits():
    class Reverse:
        def score(self, query, docs):
            return [float(i) for i in range(len(docs))]              # last candidate scores highest
    base, _ = _retriever()
    rer, _ = _retriever(reranker=Reverse())
    plain = [d.metadata["chunk_id"] for d in base.search("revenue", k=8)]
    ranked = rer.search("revenue", k=3)
    assert len(ranked) == 3 and "rerank" in ranked[0].metadata["retrieval"]
    assert ranked[0].metadata["chunk_id"] == plain[-1] or ranked[0].metadata["chunk_id"] != plain[0]


# ── service / cache ─────────────────────────────────────────────────────────────

def test_service_builds_once_then_serves_from_cache(tmp_path):
    edgar = FakeEdgar()
    FilingService(cfg(tmp_path, chunk_size=400, chunk_overlap=50), edgar=edgar, embeddings=HashEmbeddings()).get("acme")
    assert (edgar.latest_calls, edgar.download_calls) == (1, 1)

    # "restart": a new service instance must reuse the on-disk cache
    s2 = FilingService(cfg(tmp_path, chunk_size=400, chunk_overlap=50), edgar=edgar, embeddings=HashEmbeddings())
    idx = s2.get("ACME")
    assert (edgar.latest_calls, edgar.download_calls) == (1, 1)
    assert idx.manifest["n_chunks"] == len(idx.docs) > 0
    assert idx.retriever.search("tariffs", k=2, sections=["1A"])
    assert s2.get("ACME") is idx                                      # in-memory hit


def test_service_refreshes_only_when_stale_and_newer(tmp_path):
    kw = dict(chunk_size=400, chunk_overlap=50)
    edgar = FakeEdgar()
    FilingService(cfg(tmp_path, **kw), edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    mpath = tmp_path / "cache" / "ACME" / "manifest.json"
    m = json.loads(mpath.read_text()); m["fetched_at"] = "2020-01-01T00:00:00+00:00"
    mpath.write_text(json.dumps(m))

    # stale + same accession -> asks EDGAR, no re-download
    FilingService(cfg(tmp_path, **kw), edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    assert (edgar.latest_calls, edgar.download_calls) == (2, 1)

    # stale + NEW accession -> rebuild
    m = json.loads(mpath.read_text()); m["fetched_at"] = "2020-01-01T00:00:00+00:00"
    mpath.write_text(json.dumps(m))
    edgar.accession = "0000000001-25-000009"
    FilingService(cfg(tmp_path, **kw), edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    assert edgar.download_calls == 2
    assert json.loads(mpath.read_text())["accession"] == "0000000001-25-000009"


def test_service_uses_stale_cache_when_edgar_is_down(tmp_path):
    kw = dict(chunk_size=400, chunk_overlap=50)
    FilingService(cfg(tmp_path, **kw), edgar=FakeEdgar(), embeddings=HashEmbeddings()).get("ACME")
    mpath = tmp_path / "cache" / "ACME" / "manifest.json"
    m = json.loads(mpath.read_text()); m["fetched_at"] = "2020-01-01T00:00:00+00:00"
    mpath.write_text(json.dumps(m))
    idx = FilingService(cfg(tmp_path, **kw), edgar=FakeEdgar(fail=True), embeddings=HashEmbeddings()).get("ACME")
    assert idx.docs


def test_service_reindexes_from_raw_html_when_settings_change(tmp_path):
    edgar = FakeEdgar()
    FilingService(cfg(tmp_path, chunk_size=400, chunk_overlap=50), edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    idx = FilingService(cfg(tmp_path, chunk_size=800, chunk_overlap=50), edgar=edgar, embeddings=HashEmbeddings()).get("ACME")
    assert edgar.download_calls == 1                                  # raw.html reused
    assert idx.manifest["chunk_size"] == 800


def test_service_propagates_missing_filing(tmp_path):
    with pytest.raises(FilingNotFound):
        FilingService(cfg(tmp_path), edgar=FakeEdgar(missing=True), embeddings=HashEmbeddings()).get("XYZ")


# ── RAG agent: multi-query + citations ──────────────────────────────────────────

class _LLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"content": self.reply})()


def _agent(tmp_path, reply, **kw):
    c = cfg(tmp_path, chunk_size=400, chunk_overlap=50, **kw)
    svc = FilingService(c, edgar=FakeEdgar(), embeddings=HashEmbeddings())
    llm = _LLM(reply)
    return RAGAgent(svc, llm, c), llm


def test_memo_uses_one_targeted_query_per_topic_and_cites(tmp_path):
    agent, llm = _agent(tmp_path, "Risks: tariffs hurt margins [S3]. Net sales rose [S1][S2].")
    ans = agent.summarise_with_sources("ACME")
    prompt = llm.prompts[0]
    for t in MEMO_TOPICS:
        assert f"### {t.name}" in prompt
    risks_block = prompt.split("### Key risks")[1].split("###")[0]
    assert "Item 1A" in risks_block and "Item 7" not in risks_block   # section-restricted
    assert {s["id"] for s in ans.sources} == {"S1", "S2", "S3"}
    s = ans.sources[0]
    assert s["page"] >= 1 and s["url"].startswith("https://www.sec.gov/") and s["section"].startswith("Item")
    assert "SOURCES\nS1:" in ans.formatted() and "~p." in ans.formatted()


def test_question_answer_lists_only_cited_sources(tmp_path):
    agent, _ = _agent(tmp_path, "Tariffs and supply chain are risks [S1].")
    ans = agent.run_with_sources("ACME", "What risks involve tariffs?")
    assert [s["id"] for s in ans.sources] == ["S1"]


def test_uncited_answer_lists_all_retrieved_sources(tmp_path):
    agent, _ = _agent(tmp_path, "An answer with no markers.")
    ans = agent.run_with_sources("ACME", "revenue?")
    assert len(ans.sources) > 1


def test_no_10k_is_reported_not_raised(tmp_path):
    c = cfg(tmp_path)
    svc = FilingService(c, edgar=FakeEdgar(missing=True), embeddings=HashEmbeddings())
    ans = RAGAgent(svc, _LLM("x"), c).summarise_with_sources("XYZ")
    assert ans.available is False and "No annual report" in ans.formatted() and ans.sources == []


def test_restricted_ticker_list_is_honoured(tmp_path):
    agent, _ = _agent(tmp_path, "x", rag_supported_tickers=["AAPL"])
    ans = agent.run_with_sources("ACME", "q")
    assert ans.available is False and "restricted" in ans.text
