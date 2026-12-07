"""
FinSight — 10-K HTML parser

Turns an EDGAR 10-K (HTML / inline-XBRL) into clean text plus structure:

  * Sections   Item 1 Business, Item 1A Risk Factors, Item 7 MD&A, ...
  * Pages      approximate page numbers from the filing's CSS page breaks
  * Tables     rendered as "cell | cell | cell" rows so figures stay readable

Section detection: every line that looks like an "Item N." heading is a
candidate. A 10-K lists each item twice (table of contents, then the body).
  1. Big items (> ANCHOR_MIN_CHARS) keep the candidate owning the LONGEST span;
     table-of-contents entries own almost nothing.
  2. Tiny items ("Item 1B ... None.") cannot be told from their table-of-contents
     row by length, so they are placed by ORDER: after the previous item's
     heading and before the next anchor's.
Sections are then re-cut using only the chosen headings, so a stray in-text
heading cannot swallow real content.

If no usable structure is found the whole document becomes one "FULL" section,
so retrieval still works (just without section filtering).
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import List
import warnings

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

PAGE_MARK = "[[PAGE_BREAK]]"
ANCHOR_MIN_CHARS = 500          # an item this long is certainly a real body section

ITEM_TITLES = {
    "1":  "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2":  "Properties",
    "3":  "Legal Proceedings",
    "4":  "Mine Safety Disclosures",
    "5":  "Market for Registrant's Common Equity",
    "6":  "Reserved / Selected Financial Data",
    "7":  "Management's Discussion and Analysis (MD&A)",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8":  "Financial Statements and Supplementary Data",
    "9":  "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Foreign Jurisdictions That Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

_BLOCK_TAGS = ["p", "div", "br", "li", "ul", "ol", "tr", "table",
               "h1", "h2", "h3", "h4", "h5", "h6"]
_HEADING_RE = re.compile(r"^\s*item\s*(\d{1,2}[abc]?)\b\s*[\.\:\-–—|]*\s*(.*)$", re.IGNORECASE)
_XREF_REST  = re.compile(
    r"^(?:(?:of|in|and|to|under|above|below|for|as|is|are|within|herein)\b|[,;(])",
    re.IGNORECASE,
)


@dataclass
class Section:
    item:  str           # "1A", "7", ... or "FULL"
    title: str
    start: int           # offsets into ParsedFiling.text
    end:   int


@dataclass
class ParsedFiling:
    text:        str
    page_starts: List[int]
    sections:    List[Section] = field(default_factory=list)

    @property
    def has_pages(self) -> bool:
        """False when the filing has no CSS page breaks (page numbers would be fiction)."""
        return len(self.page_starts) > 1

    def page_at(self, offset: int) -> int:
        """1-based (approximate) page number containing this character offset."""
        return max(1, bisect.bisect_right(self.page_starts, offset))

    def section_text(self, section: Section) -> str:
        return self.text[section.start:section.end]


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_filing_html(html: str) -> ParsedFiling:
    lines = _html_to_lines(html)

    kept: list[str] = []
    page_starts = [0]
    pos, has_content = 0, False
    for line in lines:
        if line == PAGE_MARK:
            if has_content:
                page_starts.append(pos)
                has_content = False
            continue
        if re.fullmatch(r"\d{1,3}", line) or line.lower() == "table of contents":
            continue                                   # page numbers / back-links
        kept.append(line)
        pos += len(line) + 1
        has_content = True

    text = "\n".join(kept)
    parsed = ParsedFiling(text=text, page_starts=page_starts)
    parsed.sections = _find_sections(kept, text)
    return parsed


# ── HTML -> lines ──────────────────────────────────────────────────────────────

def _table_to_text(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = []
        for td in tr.find_all(["td", "th"]):
            t = re.sub(r"\s+", " ", td.get_text(" ", strip=True).replace("\xa0", " ")).strip()
            if t:
                cells.append(t)
        merged: list[str] = []
        for c in cells:
            if merged and merged[-1] in ("$", "(", "$("):
                merged[-1] += c                         # "$" + "1,234" -> "$1,234"
            elif c in (")", "%", ")%") and merged:
                merged[-1] += c
            else:
                merged.append(c)
        if merged:
            rows.append(" | ".join(merged))
    return "\n".join(rows)


def _html_to_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")

    for t in soup.find_all(["script", "style", "ix:header"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        t.decompose()

    # Page breaks (before tables are flattened, so we don't lose the markers)
    for el in soup.find_all(style=re.compile(r"page-break-(before|after)\s*:\s*always", re.I)):
        marker = NavigableString(f"\n{PAGE_MARK}\n")
        if re.search(r"page-break-before\s*:\s*always", el.get("style", ""), re.I):
            el.insert_before(marker)
        else:
            el.insert_after(marker)

    for table in soup.find_all("table"):
        if table.parent is None:
            continue
        table.replace_with(NavigableString("\n" + _table_to_text(table) + "\n"))

    for tag in soup.find_all(_BLOCK_TAGS):
        if tag.name == "br":
            tag.replace_with("\n")
        else:
            tag.insert_before("\n")
            tag.insert_after("\n")

    raw = soup.get_text().replace("\xa0", " ").replace("\u200b", "")
    lines = []
    for ln in raw.split("\n"):
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if ln:
            lines.append(ln)
    return lines


# ── Section detection ──────────────────────────────────────────────────────────

def _find_sections(lines: list[str], text: str) -> list[Section]:
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1

    # candidate headings: (line_index, item)
    cands: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        if len(ln) > 160:
            continue
        m = _HEADING_RE.match(ln)
        if not m:
            continue
        item = m.group(1).upper()
        rest = m.group(2).strip()
        if item not in ITEM_TITLES:
            continue
        if rest and _XREF_REST.match(rest):             # "Item 1A of this report..."
            continue
        if rest.endswith(".") and len(rest) > 80:       # a sentence, not a heading
            continue
        cands.append((i, item))

    if not cands:
        return _full_document(text)

    # pass 1: ANCHORS = items with a big body. The candidate owning the longest
    # span is the real heading (table-of-contents entries own almost nothing).
    spans = []
    for n, (i, item) in enumerate(cands):
        end_line = cands[n + 1][0] if n + 1 < len(cands) else len(lines)
        end_off  = offsets[end_line] if end_line < len(lines) else len(text)
        spans.append((end_off - offsets[i], i, item))
    best: dict[str, tuple[int, int]] = {}
    for length, i, item in spans:
        if item not in best or length > best[item][0]:
            best[item] = (length, i)
    chosen_idx: dict[str, int] = {item: i for item, (length, i) in best.items()
                                  if length > ANCHOR_MIN_CHARS}

    # pass 2: tiny items ("Item 1B ... None.") cannot be told apart from their
    # table-of-contents row by length. Place them by order instead: the heading
    # must sit after the previous item and before the next anchor.
    order = list(ITEM_TITLES)
    for item in order:
        if item in chosen_idx:
            continue
        pos = order.index(item)
        lo = max((chosen_idx[o] for o in order[:pos] if o in chosen_idx), default=-1)
        hi = min((chosen_idx[o] for o in order[pos + 1:] if o in chosen_idx), default=len(lines))
        window = [i for i, it in cands if it == item and lo < i < hi]
        if window:
            chosen_idx[item] = window[0]

    # re-cut using only the chosen headings, in document order
    chosen = sorted((i, item) for item, i in chosen_idx.items())
    sections: list[Section] = []
    for n, (i, item) in enumerate(chosen):
        start = offsets[i + 1] if i + 1 < len(lines) else len(text)
        end_line = chosen[n + 1][0] if n + 1 < len(chosen) else len(lines)
        end = offsets[end_line] if end_line < len(lines) else len(text)
        if end > start:
            sections.append(Section(item=item, title=ITEM_TITLES[item], start=start, end=end))

    substantive = [s for s in sections if s.end - s.start > 500]
    if len(substantive) < 3:                            # structure not trustworthy
        return _full_document(text)
    return sections


def _full_document(text: str) -> list[Section]:
    return [Section(item="FULL", title="Full document", start=0, end=len(text))]
