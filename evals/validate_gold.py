"""
Check the approved gold set against the REAL filings before running any evaluation.

    python -m evals.validate_gold

For every approved question it verifies that
  * required fields are present and ids are unique,
  * each evidence string really occurs in the filing text (typos and bad copies
    are the main way a gold set silently ruins an evaluation),
  * the evidence sits inside the 10-K item you labelled it with,
and prints the distribution by ticker and type. Exit code 1 if anything is wrong.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

from evals.common import GOLD_DIR, GoldError, load_gold, make_config, normalize
from src.rag.parser import parse_filing_html

MIN_RECOMMENDED = 30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", default=str(GOLD_DIR))
    ap.add_argument("--tickers", nargs="*")
    args = ap.parse_args()

    try:
        gold = load_gold(Path(args.gold_dir), args.tickers)
    except GoldError as e:
        print(f"GOLD FILE ERROR: {e}")
        return 1
    if not gold:
        print(f"No approved questions found in {args.gold_dir}. "
              "See evals/README.md for how to create them.")
        return 1

    cfg = make_config()
    errors, warnings = 0, 0
    filings = {}
    for ticker in sorted({g.ticker for g in gold}):
        raw = Path(cfg.filings_cache_dir) / ticker / "raw.html"
        if not raw.exists():
            print(f"[{ticker}] no cached filing at {raw}. Run: python cli.py --ingest {ticker}")
            errors += 1
            continue
        parsed = parse_filing_html(raw.read_text(encoding="utf-8"))
        sections = {s.item: normalize(parsed.section_text(s)) for s in parsed.sections}
        filings[ticker] = (normalize(parsed.text), sections)

    for g in gold:
        if g.ticker not in filings or not g.answerable:
            continue
        full, sections = filings[g.ticker]
        for ev in g.evidence:
            e = normalize(ev)
            if e not in full:
                print(f"ERROR   {g.id}: evidence not found in the {g.ticker} filing: {ev[:80]!r}")
                errors += 1
            elif g.item.upper() in sections and e not in sections[g.item.upper()]:
                where = [it for it, txt in sections.items() if e in txt]
                print(f"WARNING {g.id}: evidence is in Item {where}, but item says {g.item!r}")
                warnings += 1

    print("\nApproved questions by ticker / type:")
    by = collections.Counter((g.ticker, g.type) for g in gold)
    for (t, ty), n in sorted(by.items()):
        print(f"  {t:<6} {ty:<15} {n}")
    answerable = sum(g.answerable for g in gold)
    print(f"\nTotal approved: {len(gold)} ({answerable} answerable)")
    if answerable < MIN_RECOMMENDED:
        print(f"NOTE: fewer than {MIN_RECOMMENDED} answerable questions; confidence intervals will be wide.")
    print(f"{errors} error(s), {warnings} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
