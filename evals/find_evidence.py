"""
Find exact passages in a cached 10-K to use as gold EVIDENCE strings.

    python -m evals.find_evidence AAPL "services net sales"
    python -m evals.find_evidence AAPL "supply chain" --item 1A --max 5 --width 220

Prints each match with its 10-K item and approximate page, plus the surrounding
text exactly as FinSight parsed it. Copy a 30-160 character stretch from that text
into the "evidence" field of your gold question. Matching ignores case and extra
whitespace, but the words and numbers must be identical. Table rows are shown as
"cell | cell | cell"; prefer prose sentences when you can.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from evals.common import make_config
from src.rag.parser import parse_filing_html


def find(parsed, query: str, item: str | None = None, max_hits: int = 8, width: int = 200):
    """Yield (item, page, snippet) for each case-insensitive occurrence of query."""
    pattern = re.compile(re.escape(query).replace(r"\ ", r"\s+"), re.IGNORECASE)
    n = 0
    for m in pattern.finditer(parsed.text):
        sec = next((s for s in parsed.sections if s.start <= m.start() < s.end), None)
        sec_item = sec.item if sec else "?"
        if item and sec_item.upper() != item.upper():
            continue
        page = parsed.page_at(m.start()) if parsed.has_pages else None
        yield sec_item, page, parsed.text[m.start(): m.start() + width].replace("\n", " / ")
        n += 1
        if n >= max_hits:
            return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ticker")
    ap.add_argument("query")
    ap.add_argument("--item", help="only matches inside this 10-K item (e.g. 1A, 7)")
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--width", type=int, default=200)
    args = ap.parse_args()

    cfg = make_config()
    raw = Path(cfg.filings_cache_dir) / args.ticker.upper() / "raw.html"
    if not raw.exists():
        raise SystemExit(f"No cached filing at {raw}. Run: python cli.py --ingest {args.ticker.upper()}")
    parsed = parse_filing_html(raw.read_text(encoding="utf-8"))
    hits = list(find(parsed, args.query, args.item, args.max, args.width))
    if not hits:
        print("No matches. Try fewer or different words.")
    for item, page, snippet in hits:
        where = f"Item {item}" + (f", ~p.{page}" if page else "")
        print(f"[{where}]\n  {snippet}\n")


if __name__ == "__main__":
    main()
