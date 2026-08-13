from __future__ import annotations

from typing import Iterable, List, Tuple

from academic_deepsearch.models import DiscardRecord, Paper

MISSING_ABSTRACT_REASON = "Missing abstract"


def filter_missing_abstracts(
    papers: Iterable[Paper],
) -> Tuple[List[Paper], List[DiscardRecord]]:
    kept: List[Paper] = []
    discarded: List[DiscardRecord] = []
    for paper in papers:
        snippet = (paper.snippet or "").strip()
        if not snippet:
            discarded.append(
                DiscardRecord(
                    url=paper.url,
                    title=paper.title,
                    reason=MISSING_ABSTRACT_REASON,
                    publisher=paper.publisher or "Unknown",
                )
            )
        else:
            kept.append(paper)
    return kept, discarded
