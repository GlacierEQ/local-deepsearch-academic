from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from academic_deepsearch.models import ResearchConfig
from academic_deepsearch.progress import ProgressReporter
from academic_deepsearch.search.base import PaperSearcher


@dataclass
class PipelineContext:
    config: ResearchConfig
    searcher: PaperSearcher
    llm: Any
    summarizer: Any
    embeddings: Any
    reporter: ProgressReporter
    session_id: str
    checkpoint_path: Optional[str] = None
