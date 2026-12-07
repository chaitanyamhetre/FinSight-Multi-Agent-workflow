"""
Retrieval metrics. Pure functions over ranked lists: no models, no I/O.

A retrieved chunk is RELEVANT if it contains (after normalisation) at least one
of the gold evidence strings. This definition does not depend on chunk ids or
chunk size, so configurations with different chunking are scored on equal terms.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Set

from evals.common import normalize


def evidence_matches(chunk_text: str, evidence: Sequence[str]) -> Set[int]:
    """Indices of the evidence strings contained in this chunk."""
    norm = normalize(chunk_text)
    return {i for i, e in enumerate(evidence) if normalize(e) in norm}


def hit_at_k(relevant_flags: Sequence[bool], k: int) -> float:
    """1.0 if any of the top-k retrieved chunks is relevant."""
    return 1.0 if any(relevant_flags[:k]) else 0.0


def reciprocal_rank(relevant_flags: Sequence[bool], k_max: int) -> float:
    """1 / rank of the first relevant chunk within the top k_max (0 if none)."""
    for rank, flag in enumerate(relevant_flags[:k_max], start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def evidence_recall_at_k(per_rank_matches: Sequence[Set[int]], n_evidence: int, k: int) -> float:
    """Fraction of the gold evidence strings found anywhere in the top-k chunks."""
    if n_evidence == 0:
        return float("nan")
    found: Set[int] = set()
    for m in per_rank_matches[:k]:
        found |= m
    return len(found) / n_evidence


def section_hit_at_k(retrieved_items: Sequence[str], gold_item: str, k: int) -> float:
    """1.0 if any top-k chunk comes from the 10-K item that holds the answer."""
    g = gold_item.upper()
    return 1.0 if any(str(i).upper() == g for i in retrieved_items[:k]) else 0.0


def score_query(
    chunk_texts: Sequence[str],
    chunk_items: Sequence[str],
    evidence: Sequence[str],
    gold_item: str,
    ks: Sequence[int],
) -> Dict[str, float]:
    """All metrics for ONE query given its ranked chunks (best first)."""
    per_rank = [evidence_matches(t, evidence) for t in chunk_texts]
    flags = [bool(m) for m in per_rank]
    out: Dict[str, float] = {"mrr": reciprocal_rank(flags, max(ks))}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(flags, k)
        out[f"evidence_recall@{k}"] = evidence_recall_at_k(per_rank, len(evidence), k)
        out[f"section_hit@{k}"] = section_hit_at_k(chunk_items, gold_item, k)
    return out
