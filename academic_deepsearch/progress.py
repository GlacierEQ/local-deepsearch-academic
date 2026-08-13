from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProgressReporter(Protocol):
    def write(self, message: str) -> None: ...

    def info(self, message: str) -> None: ...

    def warn(self, message: str) -> None: ...

    def error(self, message: str) -> None: ...

    def progress(self, fraction: float, text: str = "") -> None: ...


class NullReporter:
    def write(self, message: str) -> None:
        return None

    def info(self, message: str) -> None:
        return None

    def warn(self, message: str) -> None:
        return None

    def error(self, message: str) -> None:
        return None

    def progress(self, fraction: float, text: str = "") -> None:
        return None


class RecordingReporter:
    """Test helper that stores every message."""

    def __init__(self) -> None:
        self.writes: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.progress_events: list[tuple[float, str]] = []

    def write(self, message: str) -> None:
        self.writes.append(message)

    def info(self, message: str) -> None:
        self.infos.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def progress(self, fraction: float, text: str = "") -> None:
        self.progress_events.append((fraction, text))
