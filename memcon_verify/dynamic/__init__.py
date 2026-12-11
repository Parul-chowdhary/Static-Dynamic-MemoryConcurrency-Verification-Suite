"""Dynamic Verification Package: Multi-Threaded IR VM, ShadowHeap, TraceChecker, and Fuzzer.

Exports the unified `DynamicVerifier` entry point (`verify(module, entry='main')`)
returning `DynamicVerifyResult` alongside all dynamic engine components.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from ..core.config import DynamicConfig, VerifierConfig
from ..core.diagnostics import DiagnosticCollection
from ..core.telemetry import AnalysisMetrics, BudgetTracker
from ..core.types import DataLayout
from ..frontend.ir import IRFunctionRef, IRModule, IROpcode
from .fuzzer import (
    CoverageConcurrencyFuzzer,
    FuzzResult,
    FuzzSeed,
    IRConstantDictionary,
    InputMutator,
)
from .heap_tracker import (
    BlockKind,
    BlockState,
    CallFrameInfo,
    HeapLeakReport,
    HeapSummary,
    LeakClassification,
    LeakRecord,
    MemoryBlock,
    MemoryViolation,
    ShadowHeap,
)
from .trace_checker import (
    AccessInfo,
    Epoch,
    LockMode,
    LockOrderEdge,
    TraceChecker,
    TraceViolation,
    VarState,
    VectorClock,
)
from .vm import (
    CallFrame,
    IRVirtualMachine,
    NondetInputProvider,
    PCTScheduler,
    RandomYieldScheduler,
    RoundRobinScheduler,
    ThreadScheduler,
    ThreadStatus,
    VMRunResult,
    VMThread,
)


@dataclass
class DynamicVerifyResult:
    """Unified verification report produced by DynamicVerifier.verify()."""

    diagnostics: DiagnosticCollection = field(default_factory=DiagnosticCollection)
    runs_executed: int = 0
    total_steps: int = 0
    covered_blocks: Set[Tuple[str, str]] = field(default_factory=set)
    covered_edges: Set[Tuple[str, str, str]] = field(default_factory=set)
    total_blocks: int = 0
    coverage_ratio: float = 0.0
    heap_summary: HeapSummary = field(default_factory=HeapSummary)
    metrics: AnalysisMetrics = field(default_factory=AnalysisMetrics)
    run_results: List[VMRunResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diagnostics": [d.to_dict() for d in self.diagnostics.sorted_items()],
            "summary": self.diagnostics.summary_counts(),
            "runs_executed": self.runs_executed,
            "total_steps": self.total_steps,
            "covered_blocks_count": len(self.covered_blocks),
            "total_blocks": self.total_blocks,
            "coverage_ratio": round(self.coverage_ratio, 4),
            "heap_summary": self.heap_summary.to_dict(),
            "metrics": self.metrics.to_dict(),
        }


class DynamicVerifier:
    """Unified coordinator running VM execution, PCT schedule exploration, and coverage fuzzing."""

    def __init__(
        self,
        config: Optional[DynamicConfig] = None,
        verifier_config: Optional[VerifierConfig] = None,
        layout: Optional[DataLayout] = None,
        check_signed_overflow: bool = False,
    ) -> None:
        if verifier_config is not None:
            self.config = config or verifier_config.dynamic
            self.time_budget_seconds = verifier_config.time_budget_seconds
            self.include_refuted = verifier_config.report.include_refuted
        else:
            self.config = config or DynamicConfig()
            self.time_budget_seconds = 120.0
            self.include_refuted = False
        self.layout = layout or DataLayout()
        self.check_signed_overflow = check_signed_overflow

    def run_single(
        self,
        module: IRModule,
        entry: str = "main",
        scheduler: Optional[ThreadScheduler] = None,
        inputs: Sequence[int] = (),
        fallback_seed: int = 0,
    ) -> VMRunResult:
        """Execute a single concrete run of `module` under the provided scheduler and input tape."""
        vm = IRVirtualMachine(
            config=self.config,
            layout=self.layout,
            check_signed_overflow=self.check_signed_overflow,
        )
        return vm.run(
            module,
            entry=entry,
            scheduler=scheduler,
            inputs=inputs,
            fallback_seed=fallback_seed,
        )

    def verify(self, module: IRModule, entry: str = "main") -> DynamicVerifyResult:
        """Verify an IRModule dynamically using concrete VM execution, PCT, and coverage fuzzing."""
        metrics = AnalysisMetrics()
        budget = BudgetTracker(max_seconds=self.time_budget_seconds)
        diagnostics = DiagnosticCollection(include_refuted=self.include_refuted)

        if not self.config.enabled:
            return DynamicVerifyResult(diagnostics=diagnostics, metrics=metrics)

        entry_fn = module.get_function(entry)
        if entry_fn is None or entry_fn.is_declaration:
            return DynamicVerifyResult(diagnostics=diagnostics, metrics=metrics)

        total_blocks = self._count_reachable_blocks(module, entry)
        has_nondet = self._has_opcode(module, IROpcode.NONDET)
        has_threads = self._has_opcode(module, IROpcode.THREAD_SPAWN)

        runs_executed = 0
        total_steps = 0
        covered_blocks: Set[Tuple[str, str]] = set()
        covered_edges: Set[Tuple[str, str, str]] = set()
        run_results: List[VMRunResult] = []
        best_heap = HeapSummary()

        def record_run(r: VMRunResult) -> None:
            nonlocal runs_executed, total_steps, best_heap
            runs_executed += 1
            total_steps += r.steps_executed
            covered_blocks.update(r.covered_blocks)
            covered_edges.update(r.covered_edges)
            run_results.append(r)
            for d in r.diagnostics:
                diagnostics.add(d)
            if (
                runs_executed == 1
                or r.heap_summary.total_leaked_bytes > best_heap.total_leaked_bytes
                or (
                    r.heap_summary.total_leaked_bytes == best_heap.total_leaked_bytes
                    and r.heap_summary.total_allocations > best_heap.total_allocations
                )
            ):
                best_heap = r.heap_summary

        # Phase 1: Deterministic baseline RoundRobin run
        with metrics.measure("dynamic_baseline") as pm:
            baseline = self.run_single(
                module,
                entry=entry,
                scheduler=RoundRobinScheduler(),
                inputs=(),
                fallback_seed=self.config.fuzz_seed,
            )
            record_run(baseline)
            pm.steps = baseline.steps_executed
            pm.items_analyzed = 1

        max_conc_steps = max(16, baseline.concurrent_steps)

        # Phase 2: PCT probabilistic schedule exploration for concurrent programs
        if has_threads and self.config.pct_num_runs > 0 and not budget.is_exceeded():
            with metrics.measure("dynamic_pct") as pm:
                pct_steps = 0
                for idx in range(self.config.pct_num_runs):
                    if budget.is_exceeded():
                        break
                    depth = (
                        self.config.pct_depth_bound
                        if idx % 2 == 0
                        else max(2, min(self.config.pct_depth_bound + 1, 4))
                    )
                    sched = PCTScheduler(
                        seed=self.config.fuzz_seed + idx * 97 + 1,
                        max_threads=self.config.max_threads,
                        depth_bound=depth,
                        estimated_steps=max(16, int(max_conc_steps * 1.25)),
                    )
                    res = self.run_single(
                        module,
                        entry=entry,
                        scheduler=sched,
                        inputs=(),
                        fallback_seed=self.config.fuzz_seed + idx,
                    )
                    record_run(res)
                    pct_steps += res.steps_executed
                    if res.concurrent_steps > max_conc_steps:
                        max_conc_steps = res.concurrent_steps
                pm.steps = pct_steps
                pm.items_analyzed = self.config.pct_num_runs

        # Phase 3: Coverage-guided input + schedule fuzzing when nondet inputs or threads exist
        if (has_nondet or has_threads) and self.config.fuzz_iterations > 0 and not budget.is_exceeded():
            with metrics.measure("dynamic_fuzzer") as pm:
                fuzzer = CoverageConcurrencyFuzzer(
                    config=self.config,
                    layout=self.layout,
                    check_signed_overflow=self.check_signed_overflow,
                )
                fuzz_res = fuzzer.fuzz(
                    module,
                    entry=entry,
                    initial_runs=run_results,
                    budget=budget,
                )
                # Absorb newly executed fuzz runs without double-counting pilot runs
                extra_runs = fuzz_res.runs_executed - len(run_results)
                if extra_runs > 0:
                    runs_executed += extra_runs
                if fuzz_res.total_steps > total_steps:
                    total_steps = fuzz_res.total_steps
                covered_blocks.update(fuzz_res.covered_blocks)
                covered_edges.update(fuzz_res.covered_edges)
                for d in fuzz_res.diagnostics:
                    diagnostics.add(d)
                if fuzz_res.best_heap_summary.total_leaked_bytes > best_heap.total_leaked_bytes:
                    best_heap = fuzz_res.best_heap_summary
                pm.steps = fuzz_res.total_steps
                pm.items_analyzed = max(0, extra_runs)

        metrics.total_duration_seconds = budget.elapsed()
        cov_ratio = min(1.0, len(covered_blocks) / max(1, total_blocks))
        return DynamicVerifyResult(
            diagnostics=diagnostics,
            runs_executed=runs_executed,
            total_steps=total_steps,
            covered_blocks=covered_blocks,
            covered_edges=covered_edges,
            total_blocks=total_blocks,
            coverage_ratio=cov_ratio,
            heap_summary=best_heap,
            metrics=metrics,
            run_results=run_results,
        )

    @staticmethod
    def _has_opcode(module: IRModule, opcode: IROpcode) -> bool:
        for fn in module.defined_functions():
            for _, ins in fn.all_instructions():
                if ins.opcode == opcode:
                    return True
        return False

    @staticmethod
    def _count_reachable_blocks(module: IRModule, entry: str) -> int:
        module.rebuild_call_graph()
        reachable_funcs: Set[str] = set()
        q: Deque[str] = deque([entry])
        while q:
            fn_name = q.popleft()
            if fn_name in reachable_funcs:
                continue
            fn = module.get_function(fn_name)
            if fn is None or fn.is_declaration:
                continue
            reachable_funcs.add(fn_name)
            for succ in module.call_graph.successors(fn_name):
                if succ not in reachable_funcs:
                    q.append(succ)
            # Also follow functions referenced via function pointers
            for _, ins in fn.all_instructions():
                for op in ins.used_values():
                    if isinstance(op, IRFunctionRef) and op.name not in reachable_funcs:
                        q.append(op.name)

        total = 0
        for fn_name in reachable_funcs:
            fn = module.get_function(fn_name)
            if fn is not None and not fn.is_declaration:
                total += len(fn.blocks)
        return max(1, total)


__all__ = [
    "AccessInfo",
    "BlockKind",
    "BlockState",
    "CallFrame",
    "CallFrameInfo",
    "CoverageConcurrencyFuzzer",
    "DynamicVerifier",
    "DynamicVerifyResult",
    "Epoch",
    "FuzzResult",
    "FuzzSeed",
    "HeapLeakReport",
    "HeapSummary",
    "IRConstantDictionary",
    "IRVirtualMachine",
    "InputMutator",
    "LeakClassification",
    "LeakRecord",
    "LockMode",
    "LockOrderEdge",
    "MemoryBlock",
    "MemoryViolation",
    "NondetInputProvider",
    "PCTScheduler",
    "RandomYieldScheduler",
    "RoundRobinScheduler",
    "ShadowHeap",
    "ThreadScheduler",
    "ThreadStatus",
    "TraceChecker",
    "TraceViolation",
    "VMRunResult",
    "VMThread",
    "VarState",
    "VectorClock",
]
