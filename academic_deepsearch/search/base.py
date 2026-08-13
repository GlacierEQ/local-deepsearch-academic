from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from academic_deepsearch.models import SearchOutcome
from academic_deepsearch.progress import ProgressReporter


@runtime_checkable
class PaperSearcher(Protocol):
    def search(
        self,
        query: str,
        max_results: int,
        publishers: Sequence[str],
        reporter: ProgressReporter | None = None,
    ) -> SearchOutcome: ...
