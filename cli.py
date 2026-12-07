"""
Run FinSight from the terminal.

    python cli.py AAPL                                      # full memo
    python cli.py AAPL --query "What are the main risks?"   # routed question
    python cli.py --ingest NVDA                             # fetch + index a 10-K, print diagnostics
    python cli.py --graph                                   # print the Mermaid diagram

Environment:
    GROQ_API_KEY     required for memo/question runs
    SEC_USER_AGENT   required, e.g. "Jane Doe jane@example.com" (SEC fair-access policy)
"""
import argparse
import collections
import os

from src.config import FinSightConfig


def ingest(config: FinSightConfig, ticker: str) -> None:
    """Smoke test for the EDGAR -> parse -> chunk -> embed -> retrieve path."""
    from src.rag.service import FilingService

    index = FilingService(config).get(ticker)
    m = index.manifest
    print(f"\n{m['company']}  10-K FY{m['report_date'][:4]}  filed {m['filing_date']}")
    print(f"{m['url']}\n{m['n_chunks']} chunks, cached in {config.filings_cache_dir}/{m['ticker']}\n")

    per_item = collections.Counter(d.metadata["item"] for d in index.docs)
    print("Chunks per section:")
    for item, n in sorted(per_item.items()):
        title = next(d.metadata["section_title"] for d in index.docs if d.metadata["item"] == item)
        print(f"  Item {item:<4} {title[:48]:<48} {n:>4}")

    for q, sections in [("What are the most significant risk factors?", ["1A"]),
                        ("How did revenue and operating income change?", ["7"])]:
        print(f"\nQ: {q}  (sections={sections})")
        for d in index.retriever.search(q, k=3, sections=sections):
            m_ = d.metadata
            print(f"  - Item {m_['item']} ~p.{m_['page']}  {d.page_content.split(chr(10),1)[1][:110]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker", nargs="?", default="AAPL")
    ap.add_argument("--query", default=None)
    ap.add_argument("--ingest", metavar="TICKER", default=None)
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()

    config = FinSightConfig(groq_api_key=os.environ.get("GROQ_API_KEY", "")).apply_env()

    if args.ingest:
        ingest(config, args.ingest.upper())
        return

    from src.workflow import build_pipeline
    pipeline = build_pipeline(config)

    if args.graph:
        print(pipeline.mermaid())
        return

    state = pipeline.run(args.ticker, args.query)
    print("\n=== TRACE ===")
    for t in state["trace"]:
        print(f"{t['node']:<14} {t['status']:<7} {t['seconds']:>6}s  {t['note']}")
    print("\n=== CRITIQUE ===")
    print(state.get("critique"))
    print("\n=== REPORT ===\n" + state["report"])


if __name__ == "__main__":
    main()
