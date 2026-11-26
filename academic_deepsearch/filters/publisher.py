from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

from academic_deepsearch.models import DiscardRecord, Paper


def match_publisher(journal_name: Optional[str], publishers: Sequence[str]) -> Tuple[bool, str]:
    """Return (passes, assigned_publisher).

    Empty ``publishers`` keeps everything as ``Uncategorized``.
    A single-word journal name matches the special ``Scholar`` filter.
    """
    if not publishers:
        return True, "Uncategorized"
    if not journal_name:
        return False, "Unknown"
    for pub_filter in publishers:
        if pub_filter.lower() in journal_name.lower():
            return True, pub_filter
    if len(journal_name.split()) == 1 and "Scholar" in publishers:
        return True, "Scholar"
    return False, journal_name


def filter_by_publisher(
    papers: Iterable[Paper], publishers: Sequence[str]
) -> Tuple[List[Paper], List[DiscardRecord], dict[str, int]]:
    kept: List[Paper] = []
    discarded: List[DiscardRecord] = []
    counts: Counter[str] = Counter()

    for paper in papers:
        passes, found = match_publisher(paper.publisher, publishers)
        if passes:
            updated = paper.model_copy(update={"publisher": found})
            kept.append(updated)
            counts[found] += 1
        else:
            discarded.append(
                DiscardRecord(
                    url=paper.url,
                    title=paper.title,
                    reason="Publisher does not match filter",
                    publisher=paper.publisher or "Unknown",
                )
            )
    return kept, discarded, dict(counts)
