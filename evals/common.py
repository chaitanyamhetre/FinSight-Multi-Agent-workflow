"""
Shared helpers for the FinSight evaluation scripts.

Everything the evaluations measure is computed from REAL filings and
HUMAN-APPROVED gold questions. Nothing here generates data or results.
"""
from __future__ import annotations

import datetime as _dt
import json
import random
import re
import shutil
import statistics
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from src.config import FinSightConfig

EVAL_DIR    = Path(__file__).resolve().parent
GOLD_DIR    = EVAL_DIR / "gold"
DRAFTS_DIR  = EVAL_DIR / "drafts"
RESULTS_DIR = EVAL_DIR / "results"

QUESTION_TYPES = {"factual_number", "factual_text", "risk", "strategy",
                  "multi_section", "unanswerable"}
STATUSES = {"draft", "approved"}


# ── text normalisation (used to match evidence against chunks) ─────────────────

_TRANS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", "\u2212": "-"})


def normalize(text: str) -> str:
    """Case/whitespace/quote-insensitive form used for all evidence matching."""
    t = unicodedata.normalize("NFKC", text).translate(_TRANS).lower()
    return re.sub(r"\s+", " ", t).strip()


# ── gold set ───────────────────────────────────────────────────────────────────

class GoldError(ValueError):
    pass


@dataclass
class GoldItem:
    id:               str
    ticker:           str
    question:         str
    type:             str
    reference_answer: str
    item:             str = ""                 # 10-K item holding the evidence ("1A", "7", ...)
    evidence:         List[str] = field(default_factory=list)   # verbatim phrases from the filing
    status:           str = "draft"
    notes:            str = ""
    source_chunk_id:  str = ""                 # set by draft_questions.py (provenance only)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    def problems(self) -> List[str]:
        out = []
        if not self.id:
            out.append("missing id")
        if not self.ticker:
            out.append("missing ticker")
        if len(self.question.strip()) < 10:
            out.append("question too short")
        if self.type not in QUESTION_TYPES:
            out.append(f"type must be one of {sorted(QUESTION_TYPES)}")
        if self.status not in STATUSES:
            out.append(f"status must be one of {sorted(STATUSES)}")
        if not self.reference_answer.strip():
            out.append("missing reference_answer")
        if self.answerable:
            if not self.item:
                out.append("missing item (10-K item containing the evidence)")
            if not self.evidence:
                out.append("answerable questions need at least one evidence string")
            for e in self.evidence:
                if len(normalize(e)) < 8:
                    out.append(f"evidence too short to be reliable: {e!r}")
        return out


def load_gold(
    directory: Path = GOLD_DIR,
    tickers: Optional[Sequence[str]] = None,
    only_approved: bool = True,
    answerable_only: bool = False,
) -> List[GoldItem]:
    items: List[GoldItem] = []
    seen: set[str] = set()
    want = {t.upper() for t in tickers} if tickers else None
    for path in sorted(Path(directory).glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{path.name}:{n}"
            try:
                row = json.loads(line)
                known = {k: row[k] for k in GoldItem.__dataclass_fields__ if k in row}
                gi = GoldItem(**known)
            except (json.JSONDecodeError, TypeError) as e:
                raise GoldError(f"{where}: {e}") from e
            gi.ticker = gi.ticker.upper()
            if gi.id in seen:
                raise GoldError(f"{where}: duplicate id {gi.id!r}")
            seen.add(gi.id)
            if only_approved and gi.status != "approved":
                continue
            if want and gi.ticker not in want:
                continue
            if answerable_only and not gi.answerable:
                continue
            probs = gi.problems()
            if probs:
                raise GoldError(f"{where} ({gi.id}): " + "; ".join(probs))
            items.append(gi)
    return items


# ── configuration / indexes ────────────────────────────────────────────────────

def make_config(**overrides) -> FinSightConfig:
    return FinSightConfig(groq_api_key="", **overrides).apply_env()


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def seed_eval_cache(main_dir: Path, dst_dir: Path, ticker: str) -> None:
    """
    Give an evaluation variant the SAME filing the main cache holds (so every
    variant is scored on identical text) without re-downloading it. The copied
    manifest is marked pipeline="seed", which forces a re-index from raw.html.
    """
    src, dst = main_dir / ticker, dst_dir / ticker
    if (dst / "manifest.json").exists() or not (src / "raw.html").exists():
        return
    manifest_path = src / "manifest.json"
    if not manifest_path.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "raw.html", dst / "raw.html")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pipeline"] = "seed"
    (dst / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


# ── statistics ─────────────────────────────────────────────────────────────────

def mean_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap confidence interval (small gold sets deserve error bars)."""
    vals = [float(v) for v in values]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    m = statistics.fmean(vals)
    if len(vals) < 2:
        return m, m, m
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(n_boot))
    return m, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


# ── results output ─────────────────────────────────────────────────────────────

def write_results(name: str, payload: dict, markdown: str) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    jpath = RESULTS_DIR / f"{name}_{stamp}.json"
    mpath = RESULTS_DIR / f"{name}_{stamp}.md"
    payload = {"generated_at": _dt.datetime.now().isoformat(timespec="seconds"), **payload}
    jpath.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    mpath.write_text(markdown, encoding="utf-8")
    return jpath, mpath
