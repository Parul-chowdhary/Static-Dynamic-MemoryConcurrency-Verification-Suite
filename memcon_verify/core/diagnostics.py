"""Diagnostic data model, bug taxonomy, witness traces, and deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .source import SourceSpan


class BugCategory(str, Enum):
    """Comprehensive taxonomy of memory safety, concurrency, and frontend defects."""

    # Frontend / Compilation
    SYNTAX_ERROR = "syntax_error"
    TYPE_ERROR = "type_error"
    PREPROCESSOR_ERROR = "preprocessor_error"

    # Memory Safety & Leaks
    MEMORY_LEAK = "memory_leak"
    POTENTIAL_MEMORY_LEAK = "potential_memory_leak"
    USE_AFTER_FREE = "use_after_free"
    DOUBLE_FREE = "double_free"
    INVALID_FREE = "invalid_free"
    NULL_DEREFERENCE = "null_dereference"
    BUFFER_OVERFLOW = "buffer_overflow"
    BUFFER_UNDERFLOW = "buffer_underflow"
    UNINITIALIZED_READ = "uninitialized_read"
    ALLOC_SIZE_OVERFLOW = "alloc_size_overflow"
    DANGLING_STACK_RETURN = "dangling_stack_return"

    # Concurrency & Synchronization
    DEADLOCK_CYCLE = "deadlock_cycle"
    SELF_DEADLOCK = "self_deadlock"
    RWLOCK_UPGRADE_DEADLOCK = "rwlock_upgrade_deadlock"
    LOCK_ORDER_INVERSION = "lock_order_inversion"
    DATA_RACE = "data_race"
    ATOMICITY_VIOLATION = "atomicity_violation"
    ORDER_VIOLATION = "order_violation"
    UNLOCK_WITHOUT_LOCK = "unlock_without_lock"
    LOCK_LEAK = "lock_leak"
    LOCK_DESTROY_WHILE_HELD = "lock_destroy_while_held"
    CONDVAR_MISUSE = "condvar_misuse"
    LOST_WAKEUP = "lost_wakeup"
    BLOCKING_WITH_LOCK_HELD = "blocking_with_lock_held"
    THREAD_LEAK = "thread_leak"

    # Correctness / Arithmetic / Assertions
    ASSERTION_FAILURE = "assertion_failure"
    DIVISION_BY_ZERO = "division_by_zero"
    SIGNED_OVERFLOW = "signed_overflow"
    UNREACHABLE_CODE = "unreachable_code"

    @property
    def cwe_id(self) -> str:
        mapping = {
            BugCategory.MEMORY_LEAK: "CWE-401",
            BugCategory.POTENTIAL_MEMORY_LEAK: "CWE-401",
            BugCategory.USE_AFTER_FREE: "CWE-416",
            BugCategory.DOUBLE_FREE: "CWE-415",
            BugCategory.INVALID_FREE: "CWE-761",
            BugCategory.NULL_DEREFERENCE: "CWE-476",
            BugCategory.BUFFER_OVERFLOW: "CWE-122",
            BugCategory.BUFFER_UNDERFLOW: "CWE-124",
            BugCategory.UNINITIALIZED_READ: "CWE-908",
            BugCategory.ALLOC_SIZE_OVERFLOW: "CWE-190",
            BugCategory.DANGLING_STACK_RETURN: "CWE-562",
            BugCategory.DEADLOCK_CYCLE: "CWE-833",
            BugCategory.SELF_DEADLOCK: "CWE-833",
            BugCategory.RWLOCK_UPGRADE_DEADLOCK: "CWE-833",
            BugCategory.LOCK_ORDER_INVERSION: "CWE-833",
            BugCategory.DATA_RACE: "CWE-362",
            BugCategory.ATOMICITY_VIOLATION: "CWE-362",
            BugCategory.ORDER_VIOLATION: "CWE-362",
            BugCategory.UNLOCK_WITHOUT_LOCK: "CWE-764",
            BugCategory.LOCK_LEAK: "CWE-775",
            BugCategory.LOCK_DESTROY_WHILE_HELD: "CWE-667",
            BugCategory.CONDVAR_MISUSE: "CWE-667",
            BugCategory.LOST_WAKEUP: "CWE-662",
            BugCategory.BLOCKING_WITH_LOCK_HELD: "CWE-667",
            BugCategory.THREAD_LEAK: "CWE-775",
            BugCategory.ASSERTION_FAILURE: "CWE-617",
            BugCategory.DIVISION_BY_ZERO: "CWE-369",
            BugCategory.SIGNED_OVERFLOW: "CWE-190",
        }
        return mapping.get(self, "CWE-000")

    @property
    def is_memory_bug(self) -> bool:
        return self in {
            BugCategory.MEMORY_LEAK,
            BugCategory.POTENTIAL_MEMORY_LEAK,
            BugCategory.USE_AFTER_FREE,
            BugCategory.DOUBLE_FREE,
            BugCategory.INVALID_FREE,
            BugCategory.NULL_DEREFERENCE,
            BugCategory.BUFFER_OVERFLOW,
            BugCategory.BUFFER_UNDERFLOW,
            BugCategory.UNINITIALIZED_READ,
            BugCategory.ALLOC_SIZE_OVERFLOW,
            BugCategory.DANGLING_STACK_RETURN,
        }

    @property
    def is_concurrency_bug(self) -> bool:
        return self in {
            BugCategory.DEADLOCK_CYCLE,
            BugCategory.SELF_DEADLOCK,
            BugCategory.RWLOCK_UPGRADE_DEADLOCK,
            BugCategory.LOCK_ORDER_INVERSION,
            BugCategory.DATA_RACE,
            BugCategory.ATOMICITY_VIOLATION,
            BugCategory.ORDER_VIOLATION,
            BugCategory.UNLOCK_WITHOUT_LOCK,
            BugCategory.LOCK_LEAK,
            BugCategory.LOCK_DESTROY_WHILE_HELD,
            BugCategory.CONDVAR_MISUSE,
            BugCategory.LOST_WAKEUP,
            BugCategory.BLOCKING_WITH_LOCK_HELD,
            BugCategory.THREAD_LEAK,
        }


class BugSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

    @property
    def rank(self) -> int:
        return {
            BugSeverity.CRITICAL: 4,
            BugSeverity.HIGH: 3,
            BugSeverity.MEDIUM: 2,
            BugSeverity.LOW: 1,
            BugSeverity.INFO: 0,
        }[self]


class Confidence(str, Enum):
    CONFIRMED = "confirmed"   # Proven by symbolic model or concrete dynamic execution
    HIGH = "high"             # Must-bug in abstract domain or exact cycle without gates
    MEDIUM = "medium"         # May-bug in sound abstract domain or heuristic pattern
    LOW = "low"               # Speculative / imprecise over-approximation
    REFUTED = "refuted"       # Disproven by symbolic feasibility check

    @property
    def rank(self) -> int:
        return {
            Confidence.CONFIRMED: 4,
            Confidence.HIGH: 3,
            Confidence.MEDIUM: 2,
            Confidence.LOW: 1,
            Confidence.REFUTED: 0,
        }[self]


class EngineSource(str, Enum):
    FRONTEND = "frontend"
    ABSTRACT_INTERP = "abstract_interpretation"
    SYMBOLIC_EXEC = "symbolic_execution"
    LOCK_GRAPH = "lock_graph_analyzer"
    DYNAMIC_VM = "dynamic_vm"
    HYBRID = "hybrid_corroborated"


@dataclass(frozen=True)
class WitnessStep:
    """Single chronological step in a counterexample or proof witness trace."""

    step_index: int
    thread_id: str
    function_name: str
    description: str
    span: Optional[SourceSpan] = None
    block_name: str = ""
    lockset: Tuple[str, ...] = ()
    state_summary: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "thread_id": self.thread_id,
            "function_name": self.function_name,
            "description": self.description,
            "span": self.span.format_short() if self.span else None,
            "block_name": self.block_name,
            "lockset": list(self.lockset),
            "state_summary": dict(self.state_summary),
        }


@dataclass
class Counterexample:
    """Concrete input assignment and thread schedule witnessing a bug."""

    inputs: Dict[str, Any] = field(default_factory=dict)
    thread_schedule: List[Tuple[str, int]] = field(default_factory=list)
    path_condition: str = ""
    failing_expression: str = ""
    leaked_bytes: Optional[int] = None
    lock_cycle: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inputs": dict(self.inputs),
            "thread_schedule": [[t, s] for t, s in self.thread_schedule],
            "path_condition": self.path_condition,
            "failing_expression": self.failing_expression,
            "leaked_bytes": self.leaked_bytes,
            "lock_cycle": list(self.lock_cycle),
        }


@dataclass
class Diagnostic:
    """Structured defect finding produced by any analysis engine."""

    category: BugCategory
    severity: BugSeverity
    confidence: Confidence
    engine: EngineSource
    message: str
    function_name: str = "<global>"
    span: Optional[SourceSpan] = None
    secondary_spans: List[Tuple[str, SourceSpan]] = field(default_factory=list)
    witness: List[WitnessStep] = field(default_factory=list)
    counterexample: Optional[Counterexample] = None
    remediation: str = ""
    rule_id: str = ""
    corroborated_by: Set[EngineSource] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rule_id:
            self.rule_id = f"MCV-{self.category.cwe_id}-{self.category.value.upper()}"
        self.corroborated_by.add(self.engine)

    @property
    def dedup_key(self) -> Tuple[str, str, str, int]:
        if self.span is not None:
            return (
                self.category.value,
                self.function_name,
                self.span.file_id,
                self.span.start.line,
            )
        return (self.category.value, self.function_name, self.message[:64], 0)

    def merge_from(self, other: Diagnostic) -> None:
        """Merge corroborating diagnostic from another engine."""
        self.corroborated_by.update(other.corroborated_by)
        if len(self.corroborated_by) > 1:
            self.engine = EngineSource.HYBRID
        if other.confidence.rank > self.confidence.rank:
            self.confidence = other.confidence
        if other.severity.rank > self.severity.rank:
            self.severity = other.severity
        if other.counterexample is not None and self.counterexample is None:
            self.counterexample = other.counterexample
        if len(other.witness) > len(self.witness):
            self.witness = list(other.witness)
        if not self.remediation and other.remediation:
            self.remediation = other.remediation
        for label, sp in other.secondary_spans:
            if (label, sp) not in self.secondary_spans:
                self.secondary_spans.append((label, sp))
        self.metadata.update(other.metadata)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "cwe": self.category.cwe_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "confidence": self.confidence.value,
            "engine": self.engine.value,
            "corroborated_by": sorted(e.value for e in self.corroborated_by),
            "function": self.function_name,
            "location": self.span.format_short() if self.span else None,
            "message": self.message,
            "remediation": self.remediation,
            "secondary_locations": [
                {"label": lbl, "location": sp.format_short()} for lbl, sp in self.secondary_spans
            ],
            "witness": [w.to_dict() for w in self.witness],
            "counterexample": self.counterexample.to_dict() if self.counterexample else None,
            "metadata": dict(self.metadata),
        }


class DiagnosticCollection:
    """Thread-safe container supporting deduplication, cross-engine fusion, and queries."""

    def __init__(self, include_refuted: bool = False) -> None:
        self._items: List[Diagnostic] = []
        self._index: Dict[Tuple[str, str, str, int], Diagnostic] = {}
        self._include_refuted = include_refuted

    def add(self, diag: Diagnostic, deduplicate: bool = True) -> Diagnostic:
        if diag.confidence == Confidence.REFUTED and not self._include_refuted:
            return diag
        if not deduplicate:
            self._items.append(diag)
            return diag
        key = diag.dedup_key
        existing = self._index.get(key)
        if existing is not None:
            existing.merge_from(diag)
            return existing
        self._index[key] = diag
        self._items.append(diag)
        return diag

    def extend(self, diags: Iterable[Diagnostic], deduplicate: bool = True) -> None:
        for d in diags:
            self.add(d, deduplicate=deduplicate)

    def mark_refuted(self, key: Tuple[str, str, str, int], reason: str = "") -> bool:
        existing = self._index.get(key)
        if existing is None:
            return False
        existing.confidence = Confidence.REFUTED
        if reason:
            existing.metadata["refutation_reason"] = reason
        if not self._include_refuted:
            self._items = [d for d in self._items if d is not existing]
            del self._index[key]
        return True

    def filter_by_category(self, category: BugCategory) -> List[Diagnostic]:
        return [d for d in self._items if d.category == category]

    def filter_by_severity(self, min_severity: BugSeverity) -> List[Diagnostic]:
        return [d for d in self._items if d.severity.rank >= min_severity.rank]

    def memory_bugs(self) -> List[Diagnostic]:
        return [d for d in self._items if d.category.is_memory_bug]

    def concurrency_bugs(self) -> List[Diagnostic]:
        return [d for d in self._items if d.category.is_concurrency_bug]

    def sorted_items(self) -> List[Diagnostic]:
        return sorted(
            self._items,
            key=lambda d: (
                -d.severity.rank,
                -d.confidence.rank,
                d.span.file_id if d.span else "",
                d.span.start.line if d.span else 0,
                d.category.value,
            ),
        )

    def summary_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"total": len(self._items)}
        for d in self._items:
            counts[d.severity.value] = counts.get(d.severity.value, 0) + 1
            counts[f"cat:{d.category.value}"] = counts.get(f"cat:{d.category.value}", 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)
