"""Telemetry, timing, step accounting, and budget enforcement across engines."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional


class BudgetExceededError(RuntimeError):
    """Raised when an analysis phase exceeds its configured wall-clock or step budget."""


@dataclass
class PhaseMetrics:
    name: str
    duration_seconds: float = 0.0
    steps: int = 0
    queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    items_analyzed: int = 0
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "duration_seconds": round(self.duration_seconds, 4),
            "steps": self.steps,
            "queries": self.queries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "items_analyzed": self.items_analyzed,
            "extra": dict(self.extra),
        }


@dataclass
class AnalysisMetrics:
    total_duration_seconds: float = 0.0
    phases: Dict[str, PhaseMetrics] = field(default_factory=dict)

    def get_phase(self, name: str) -> PhaseMetrics:
        if name not in self.phases:
            self.phases[name] = PhaseMetrics(name=name)
        return self.phases[name]

    @contextmanager
    def measure(self, phase_name: str) -> Iterator[PhaseMetrics]:
        pm = self.get_phase(phase_name)
        t0 = time.perf_counter()
        try:
            yield pm
        finally:
            pm.duration_seconds += time.perf_counter() - t0

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_duration_seconds": round(self.total_duration_seconds, 4),
            "phases": {k: v.to_dict() for k, v in self.phases.items()},
        }


class BudgetTracker:
    """Tracks wall-clock and step budgets to keep verification bounded."""

    def __init__(self, max_seconds: float = 120.0, max_steps: Optional[int] = None) -> None:
        self.max_seconds = max_seconds
        self.max_steps = max_steps
        self._start = time.perf_counter()
        self.steps = 0

    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def tick(self, count: int = 1, raise_on_exceed: bool = False) -> bool:
        self.steps += count
        exceeded = self.is_exceeded()
        if exceeded and raise_on_exceed:
            raise BudgetExceededError(
                f"Budget exceeded: elapsed={self.elapsed():.2f}s steps={self.steps}"
            )
        return not exceeded

    def is_exceeded(self) -> bool:
        if self.max_seconds > 0 and self.elapsed() >= self.max_seconds:
            return True
        if self.max_steps is not None and self.steps >= self.max_steps:
            return True
        return False
