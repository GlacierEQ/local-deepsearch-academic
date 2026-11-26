from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from academic_deepsearch.filters.publisher import match_publisher
from academic_deepsearch.models import DiscardRecord, Paper, SearchOutcome
from academic_deepsearch.progress import NullReporter, ProgressReporter


class SemanticScholarSearcher:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from semanticscholar import SemanticScholar

            self._client = SemanticScholar()
        return self._client

    def search(
        self,
        query: str,
        max_results: int,
        publishers: Sequence[str],
        reporter: ProgressReporter | None = None,
    ) -> SearchOutcome:
        reporter = reporter or NullReporter()
        papers: list[Paper] = []
        seen_urls: set[str] = set()
        journal_counts: Counter[str] = Counter()
        publisher_discards: list[DiscardRecord] = []
        missing_abstracts: list[DiscardRecord] = []

        reporter.write(
            "Stage 1: Searching Semantic Scholar API, filtering by publisher, and fetching abstracts..."
        )
        try:
            results = self._get_client().search_paper(query, bulk=True)
            total = getattr(results, "total", None)
            if total is not None:
                reporter.info(f"Found {total} results from the API.")
        except Exception as exc:
            reporter.error(f"Failed to start Semantic Scholar search: {exc}")
            return SearchOutcome()

        inspected = 0
        for paper in results:
            inspected += 1
            paper_url = getattr(paper, "url", None)
            if not paper_url or paper_url in seen_urls:
                if inspected >= max_results:
                    break
                continue
            seen_urls.add(paper_url)

            title = getattr(paper, "title", "") or ""
            journal = getattr(paper, "journal", None)
            journal_name = getattr(journal, "name", None) if journal else None
            abstract = getattr(paper, "abstract", None)

            if not abstract:
                missing_abstracts.append(
                    DiscardRecord(
                        url=paper_url,
                        title=title,
                        reason="Missing abstract",
                        publisher=journal_name or "Unknown",
                    )
                )
            else:
                passes, found = match_publisher(journal_name, publishers)
                if passes:
                    papers.append(
                        Paper(
                            url=paper_url,
                            title=title,
                            snippet=abstract,
                            publisher=found,
                        )
                    )
                    journal_counts[found] += 1
                else:
                    publisher_discards.append(
                        DiscardRecord(
                            url=paper_url,
                            title=title,
                            reason="Publisher does not match filter",
                            publisher=journal_name or "Unknown",
                        )
                    )

            if inspected % 25 == 0:
                fraction = min(1.0, inspected / max_results if max_results else 0)
                reporter.progress(fraction, f"Inspected {inspected} papers from API...")
            if inspected >= max_results:
                break

        reporter.info(
            f"API search finished. Found {len(papers)} candidate papers. "
            f"Discarded {len(publisher_discards)} for publisher mismatch and "
            f"{len(missing_abstracts)} for missing abstracts."
        )
        return SearchOutcome(
            papers=papers,
            journal_counts=dict(journal_counts),
            publisher_discards=publisher_discards,
            missing_abstract_discards=missing_abstracts,
        )
