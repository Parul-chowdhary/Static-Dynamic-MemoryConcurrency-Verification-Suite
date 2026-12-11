"""Lock-Graph Analyzer & Static Concurrency Verifier package.

Unified entry point: ``LockGraphAnalyzer.analyze(module, points_to=None)`` returning
a ``LockGraphAnalysisResult`` combining:
- Context- and flow-sensitive interprocedural lock summaries
- Concrete ``LockGraph`` with Tarjan SCC and Johnson elementary cycle discovery
- Gate-lock filtering and static thread spawn/join happens-before filtering
- Self-deadlock, rwlock-upgrade, lock-leak, unlock-without-lock, destroy-while-held,
  and blocking-with-lock-held diagnostics
- Static data-race, atomicity-violation, order-violation, and condvar misuse detection
- Global lock-hierarchy inference and minimal feedback-arc inversion reporting
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from ..core.config import LockGraphConfig, VerifierConfig
from ..core.diagnostics import BugCategory, Diagnostic, DiagnosticCollection
from ..core.telemetry import AnalysisMetrics
from ..frontend.ir import IRModule
from ..frontend.points_to_prepass import AndersenPointsToAnalyzer, PointsToResult
from .hierarchy import (
    LockHierarchyAnalyzer,
    LockHierarchyResult,
    LockInversionFinding,
    LockOrderEdgeInfo,
)
from .interprocedural_lock import (
    BlockLockState,
    BlockingWithLockHeldSite,
    CondVarOpRecord,
    DestroyWhileHeldSite,
    FunctionLockSummary,
    HeldLockEntry,
    InterproceduralLockAnalyzer,
    LockLeakSite,
    RwlockUpgradeSite,
    SelfDeadlockSite,
    SymbolicLockEdge,
    SymbolicLockRequirement,
    TrylockReturnRule,
    UnlockWithoutLockSite,
)
from .lock_graph import (
    DeadlockAnalyzer,
    DeadlockCycle,
    HappensBeforeAnalyzer,
    LockGraph,
    LockGraphBuildResult,
    LockGraphBuilder,
)
from .lock_model import (
    AccessStep,
    CondVarId,
    LockAcquisitionMode,
    LockEdgeContext,
    LockEquivalenceRegistry,
    LockId,
    MemoryLocationId,
    PointerTargetResolver,
    ProgramPoint,
    SymbolicTarget,
    TargetOriginKind,
    ThreadContext,
    TrylockPolarity,
)
from .race_detector import (
    AccessKind,
    AtomicityViolationCandidate,
    MemoryAccessSite,
    OrderViolationCandidate,
    RaceCandidate,
    StaticRaceDetector,
)


@dataclass
class LockGraphAnalysisResult:
    """Complete output of ``LockGraphAnalyzer.analyze(...)``."""

    diagnostics: DiagnosticCollection
    lock_graph: LockGraph
    cycles: List[DeadlockCycle]
    summaries: Dict[str, FunctionLockSummary]
    lock_ranks: Dict[LockId, int]
    race_candidates: List[RaceCandidate]
    metrics: AnalysisMetrics
    filtered_cycles: List[DeadlockCycle] = field(default_factory=list)
    hierarchy: Optional[LockHierarchyResult] = None
    thread_contexts: List[ThreadContext] = field(default_factory=list)
    happens_before: Optional[HappensBeforeAnalyzer] = None
    points_to: Optional[PointsToResult] = None

    def by_category(self, category: BugCategory) -> List[Diagnostic]:
        return self.diagnostics.filter_by_category(category)

    def has_category(self, category: BugCategory) -> bool:
        return bool(self.by_category(category))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.diagnostics.summary_counts(),
            "cycles": [
                {
                    "locks": [l.canonical_id for l in c.locks],
                    "threads": [t.thread_id for t in c.threads],
                    "is_multi_instance": c.is_multi_instance,
                }
                for c in self.cycles
            ],
            "filtered_cycles": [
                {
                    "locks": [l.canonical_id for l in c.locks],
                    "filtered_by_gate": c.filtered_by_gate,
                    "filtered_by_hb": c.filtered_by_hb,
                    "reason": c.gate_lock_reason or c.hb_reason,
                }
                for c in self.filtered_cycles
            ],
            "lock_ranks": {
                l.canonical_id: r
                for l, r in sorted(self.lock_ranks.items(), key=lambda kv: (kv[1], kv[0].canonical_id))
            },
            "lock_graph": self.lock_graph.to_dict(),
            "summaries": {k: v.to_dict() for k, v in sorted(self.summaries.items())},
            "metrics": self.metrics.to_dict(),
        }


class LockGraphAnalyzer:
    """Unified static concurrency analyzer coordinating summaries, cycles, races, and hierarchy."""

    def __init__(self, config: Optional[Union[LockGraphConfig, VerifierConfig]] = None) -> None:
        if isinstance(config, VerifierConfig):
            self.config = config.lock_graph
        else:
            self.config = config or LockGraphConfig()

    def analyze(
        self,
        module: IRModule,
        points_to: Optional[PointsToResult] = None,
    ) -> LockGraphAnalysisResult:
        """Run the full Lock-Graph & Static Concurrency Verification pipeline on ``module``."""
        t_start = time.perf_counter()
        metrics = AnalysisMetrics()
        diagnostics = DiagnosticCollection()

        if not self.config.enabled:
            return LockGraphAnalysisResult(
                diagnostics=diagnostics,
                lock_graph=LockGraph(),
                cycles=[],
                summaries={},
                lock_ranks={},
                race_candidates=[],
                metrics=metrics,
            )

        with metrics.measure("points_to_prepass") as pm:
            module.rebuild_call_graph()
            pts = points_to if points_to is not None else AndersenPointsToAnalyzer(module).solve()
            pm.items_analyzed = len(pts.all_locations)

        resolver = PointerTargetResolver(module, pts)

        with metrics.measure("interprocedural_summaries") as pm:
            ip_analyzer = InterproceduralLockAnalyzer(module, pts, resolver)
            summaries = ip_analyzer.analyze_all()
            pm.items_analyzed = len(summaries)

        with metrics.measure("happens_before_and_lock_graph") as pm:
            hb = HappensBeforeAnalyzer(module, resolver)
            builder = LockGraphBuilder(module, pts, summaries, resolver, happens_before=hb)
            build_res: LockGraphBuildResult = builder.build()
            pm.items_analyzed = build_res.lock_graph.graph.edge_count()
            pm.extra["thread_contexts"] = float(len(hb.thread_contexts))

        with metrics.measure("deadlock_and_lock_checks") as pm:
            dl_analyzer = DeadlockAnalyzer(self.config)
            confirmed_cycles, filtered_cycles, dl_diags = dl_analyzer.analyze(build_res)
            diagnostics.extend(dl_diags)
            pm.items_analyzed = len(confirmed_cycles) + len(filtered_cycles)
            pm.extra["confirmed_cycles"] = float(len(confirmed_cycles))
            pm.extra["filtered_cycles"] = float(len(filtered_cycles))

        with metrics.measure("static_race_detector") as pm:
            race_detector = StaticRaceDetector(
                module=module,
                points_to=pts,
                summaries=summaries,
                resolver=resolver,
                happens_before=hb,
                registry=build_res.registry,
                config=self.config,
            )
            race_candidates, race_diags = race_detector.analyze()
            diagnostics.extend(race_diags)
            pm.items_analyzed = len(race_candidates)

        with metrics.measure("lock_hierarchy") as pm:
            hier_analyzer = LockHierarchyAnalyzer(self.config)
            hierarchy = hier_analyzer.analyze(build_res.lock_graph, confirmed_cycles)
            diagnostics.extend(hierarchy.diagnostics)
            pm.items_analyzed = len(hierarchy.ranks)
            pm.extra["inversions"] = float(len(hierarchy.inversion_edges))

        metrics.total_duration_seconds = time.perf_counter() - t_start

        return LockGraphAnalysisResult(
            diagnostics=diagnostics,
            lock_graph=build_res.lock_graph,
            cycles=confirmed_cycles,
            summaries=summaries,
            lock_ranks=hierarchy.ranks,
            race_candidates=race_candidates,
            metrics=metrics,
            filtered_cycles=filtered_cycles,
            hierarchy=hierarchy,
            thread_contexts=list(hb.thread_contexts),
            happens_before=hb,
            points_to=pts,
        )


__all__ = [
    "AccessKind",
    "AccessStep",
    "AtomicityViolationCandidate",
    "BlockLockState",
    "BlockingWithLockHeldSite",
    "CondVarId",
    "CondVarOpRecord",
    "DeadlockAnalyzer",
    "DeadlockCycle",
    "DestroyWhileHeldSite",
    "FunctionLockSummary",
    "HappensBeforeAnalyzer",
    "HeldLockEntry",
    "InterproceduralLockAnalyzer",
    "LockAcquisitionMode",
    "LockEdgeContext",
    "LockEquivalenceRegistry",
    "LockGraph",
    "LockGraphAnalysisResult",
    "LockGraphAnalyzer",
    "LockGraphBuildResult",
    "LockGraphBuilder",
    "LockHierarchyAnalyzer",
    "LockHierarchyResult",
    "LockId",
    "LockInversionFinding",
    "LockLeakSite",
    "LockOrderEdgeInfo",
    "MemoryAccessSite",
    "MemoryLocationId",
    "OrderViolationCandidate",
    "PointerTargetResolver",
    "ProgramPoint",
    "RaceCandidate",
    "RwlockUpgradeSite",
    "SelfDeadlockSite",
    "StaticRaceDetector",
    "SymbolicLockEdge",
    "SymbolicLockRequirement",
    "SymbolicTarget",
    "TargetOriginKind",
    "ThreadContext",
    "TrylockPolarity",
    "TrylockReturnRule",
    "UnlockWithoutLockSite",
]
