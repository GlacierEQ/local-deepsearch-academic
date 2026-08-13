from __future__ import annotations

from typing import List, Sequence

from academic_deepsearch.filters.abstracts import filter_missing_abstracts
from academic_deepsearch.filters.publisher import filter_by_publisher
from academic_deepsearch.models import Paper, SearchOutcome
from academic_deepsearch.progress import NullReporter, ProgressReporter


def create_mock_data() -> List[Paper]:
    """Deterministic fake corpus used by debug mode and tests."""
    raw = [
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-1",
            "title": "Advanced LSTM Networks",
            "snippet": "This paper introduces a novel LSTM architecture for time-series prediction.",
            "pdf_url": "http://example.com/paper1.pdf",
            "publisher": "IEEE Transactions on Neural Networks",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-2",
            "title": "A Transformer-based Model",
            "snippet": "We present a new Transformer model for natural language understanding tasks.",
            "pdf_url": "http://example.com/paper2.pdf",
            "publisher": "ACM Transactions on Intelligent Systems",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-3",
            "title": "ML for Sensor Calibration",
            "snippet": "This work explores machine learning techniques for calibrating environmental sensors.",
            "pdf_url": "http://example.com/paper3.pdf",
            "publisher": "Springer Nature",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-4",
            "title": "Review of ML in Air Quality",
            "snippet": "A comprehensive review of machine learning applications in air quality monitoring.",
            "pdf_url": "http://example.com/paper4.pdf",
            "publisher": "Elsevier Science",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-5",
            "title": "Federated Learning for Privacy",
            "snippet": "We propose a federated learning framework that preserves user privacy.",
            "pdf_url": "http://example.com/paper5.pdf",
            "publisher": "IEEE Explorer Conference",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-6",
            "title": "Unsupervised Anomaly Detection",
            "snippet": "This paper presents an unsupervised method for detecting anomalies in industrial data.",
            "pdf_url": "http://example.com/paper6.pdf",
            "publisher": "Proceedings of the ACM",
        },
        {
            "url": "https://www.semanticscholar.org/paper/mock-paper-7",
            "title": "Novel Deep Learning Architectures",
            "snippet": None,
            "pdf_url": "http://example.com/paper7.pdf",
            "publisher": "Journal of Mock Science",
        },
    ]
    return [Paper.model_validate(item) for item in raw]


class MockSearcher:
    def __init__(self, papers: List[Paper] | None = None) -> None:
        self._papers = papers if papers is not None else create_mock_data()

    def search(
        self,
        query: str,
        max_results: int,
        publishers: Sequence[str],
        reporter: ProgressReporter | None = None,
    ) -> SearchOutcome:
        reporter = reporter or NullReporter()
        reporter.warn("DEBUG MODE: Simulating search and API-based filtering.")
        with_abstracts, missing = filter_missing_abstracts(self._papers)
        kept, pub_discards, counts = filter_by_publisher(with_abstracts, publishers)
        kept = kept[: max(0, max_results)]
        reporter.info(
            f"DEBUG MODE: API search simulation finished. Found {len(kept)} candidate papers with abstracts."
        )
        return SearchOutcome(
            papers=kept,
            journal_counts=counts,
            publisher_discards=pub_discards,
            missing_abstract_discards=missing,
        )
