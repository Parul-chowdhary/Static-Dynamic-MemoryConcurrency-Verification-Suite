"""Unified Static & Dynamic Memory & Concurrency Verification Orchestrator.

Coordinates:
1. Custom Compiler Frontend & SSA IR Builder + Optimization Passes
2. Whole-program Field-Sensitive Andersen Points-To Prepass
3. WTO Abstract Interpretation Engine (Interval, Congruence, Octagon, Bitmask, Heap, Lockset)
4. Lock-Graph Deadlock & Static Hybrid Race Analyzer
5. Custom DPLL(T) SMT Solver + Symbolic Execution (+ Abstract Warning Refutation & Source-DPOR)
6. Multi-Threaded Dynamic IR VM + ShadowHeap + FastTrack/Goodlock + PCT Coverage Fuzzer
7. Cross-Engine Diagnostic Fusion, Ranking, and Multi-Format Reporting
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..abstract_interp import AbstractInterpResult, AbstractInterpreter
from ..core.config import AnalysisProfile, VerifierConfig
from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Diagnostic,
    DiagnosticCollection,
    EngineSource,
)
from ..core.source import SourceManager
from ..core.telemetry import AnalysisMetrics, BudgetTracker
from ..dynamic import DynamicVerifier, DynamicVerifyResult
from ..frontend import (
    AndersenPointsToAnalyzer,
    CompileResult,
    ComplexityVisitor,
    FunctionMetrics,
    IRModule,
    IRPrinter,
    PointsToResult,
    compile_source,
)
from ..lock_graph import LockGraphAnalysisResult, LockGraphAnalyzer
from ..reports import HtmlReporter, JsonReporter, SarifReporter, TerminalReporter
from ..symbolic import (
    ConcurrentExecResult,
    ConcurrentSymbolicExplorer,
    SymbolicExecResult,
    SymbolicExecutor,
)


@dataclass
class VerificationResult:
    """Complete multi-engine verification outcome for a systems program."""

    module_name: str
    module: Optional[IRModule]
    source_manager: SourceManager
    diagnostics: DiagnosticCollection
    metrics: AnalysisMetrics
    compile_result: Optional[CompileResult] = None
    points_to: Optional[PointsToResult] = None
    abstract_interp: Optional[AbstractInterpResult] = None
    lock_graph: Optional[LockGraphAnalysisResult] = None
    symbolic: Optional[SymbolicExecResult] = None
    concurrent_symbolic: Optional[ConcurrentExecResult] = None
    dynamic: Optional[DynamicVerifyResult] = None
    refuted_diagnostics: List[Diagnostic] = field(default_factory=list)
    complexity_metrics: Dict[str, FunctionMetrics] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0

    @property
    def memory_bugs(self) -> List[Diagnostic]:
        return self.diagnostics.memory_bugs()

    @property
    def concurrency_bugs(self) -> List[Diagnostic]:
        return self.diagnostics.concurrency_bugs()

    def dump_ir(self) -> str:
        if self.module is None:
            return ""
        return IRPrinter.print_module(self.module)

    def render_terminal(self, use_color: bool = True) -> str:
        from ..core.config import ReportConfig

        rep = TerminalReporter(ReportConfig(use_color=use_color))
        return rep.render(
            diagnostics=self.diagnostics,
            source_manager=self.source_manager,
            metrics=self.metrics,
            module_name=self.module_name,
        )

    def render_json(self) -> str:
        extra: Dict[str, Any] = {}
        if self.lock_graph is not None:
            extra["lock_graph"] = self.lock_graph.to_dict()
        if self.dynamic is not None:
            extra["dynamic_coverage"] = {
                "runs_executed": self.dynamic.runs_executed,
                "total_steps": self.dynamic.total_steps,
                "coverage_ratio": round(self.dynamic.coverage_ratio, 4),
                "heap_summary": self.dynamic.heap_summary.to_dict(),
            }
        return JsonReporter.render(
            diagnostics=self.diagnostics,
            metrics=self.metrics,
            module_name=self.module_name,
            extra_sections=extra,
        )

    def render_sarif(self) -> str:
        return SarifReporter.render(diagnostics=self.diagnostics, module_name=self.module_name)

    def render_html(self) -> str:
        lock_nodes: List[str] = []
        lock_edges: List[Tuple[str, str, str]] = []
        lock_cycles: List[List[str]] = []
        if self.lock_graph is not None:
            lg = self.lock_graph.lock_graph
            lock_nodes = [lid.canonical_id for lid in lg.graph.nodes()]
            for u, v, ctx in lg.graph.edges():
                lbl = f"{ctx.thread_ctx.thread_id} @ {ctx.source_span.format_short() if ctx.source_span else '?'}"
                lock_edges.append((u.canonical_id, v.canonical_id, lbl))
            lock_cycles = [[l.canonical_id for l in cyc.locks] for cyc in self.lock_graph.cycles]
        return HtmlReporter.render(
            diagnostics=self.diagnostics,
            source_manager=self.source_manager,
            metrics=self.metrics,
            module_name=self.module_name,
            lock_nodes=lock_nodes,
            lock_edges=lock_edges,
            lock_cycles=lock_cycles,
        )

    def write_reports(
        self,
        json_path: Optional[str] = None,
        sarif_path: Optional[str] = None,
        html_path: Optional[str] = None,
    ) -> None:
        if json_path:
            Path(json_path).write_text(self.render_json(), encoding="utf-8")
        if sarif_path:
            Path(sarif_path).write_text(self.render_sarif(), encoding="utf-8")
        if html_path:
            Path(html_path).write_text(self.render_html(), encoding="utf-8")


class VerificationSuite:
    """Top-level coordinator running all static and dynamic verification engines."""

    _REFUTABLE_CATEGORIES = frozenset(
        {
            BugCategory.MEMORY_LEAK,
            BugCategory.POTENTIAL_MEMORY_LEAK,
            BugCategory.USE_AFTER_FREE,
            BugCategory.DOUBLE_FREE,
            BugCategory.NULL_DEREFERENCE,
            BugCategory.BUFFER_OVERFLOW,
            BugCategory.BUFFER_UNDERFLOW,
            BugCategory.DIVISION_BY_ZERO,
            BugCategory.ASSERTION_FAILURE,
        }
    )

    def __init__(self, config: Optional[VerifierConfig] = None) -> None:
        self.config = config or VerifierConfig()

    @classmethod
    def with_profile(cls, profile: AnalysisProfile) -> VerificationSuite:
        return cls(VerifierConfig.from_profile(profile))

    def verify_file(self, path: str | Path) -> VerificationResult:
        p = Path(path)
        sm = SourceManager()
        sf = sm.load_from_disk(p, alias=p.name)
        return self.verify_source(sf.content, file_id=p.name, source_manager=sm)

    def verify_source(
        self,
        source_code: str,
        file_id: str = "input.c",
        source_manager: Optional[SourceManager] = None,
    ) -> VerificationResult:
        t0 = time.perf_counter()
        metrics = AnalysisMetrics()
        sm = source_manager or SourceManager()
        if not sm.has_file(file_id):
            sm.add_file(file_id, source_code)

        diagnostics = DiagnosticCollection(include_refuted=self.config.report.include_refuted)

        with metrics.measure("frontend_compile") as pm:
            comp = compile_source(
                source_code=source_code,
                file_id=file_id,
                config=self.config.frontend,
                source_manager=sm,
            )
            for d in comp.diagnostics:
                diagnostics.add(d)
            complexity = ComplexityVisitor().analyze_unit(comp.ast)
            pm.items_analyzed = len(comp.module.defined_functions())

        # If hard syntax errors prevented valid IR, abort deep analysis cleanly
        has_syntax_err = any(
            d.category in (BugCategory.SYNTAX_ERROR, BugCategory.PREPROCESSOR_ERROR)
            and d.severity.rank >= BugSeverity.HIGH.rank
            for d in comp.diagnostics
        )
        if has_syntax_err:
            metrics.total_duration_seconds = time.perf_counter() - t0
            return VerificationResult(
                module_name=file_id,
                module=comp.module,
                source_manager=sm,
                diagnostics=diagnostics,
                metrics=metrics,
                compile_result=comp,
                complexity_metrics=complexity,
            )

        res = self.verify_ir(comp.module, source_manager=sm, compile_result=comp, existing_diagnostics=diagnostics, existing_metrics=metrics, start_time=t0)
        res.complexity_metrics = complexity
        return res

    def verify_ir(
        self,
        module: IRModule,
        source_manager: Optional[SourceManager] = None,
        compile_result: Optional[CompileResult] = None,
        existing_diagnostics: Optional[DiagnosticCollection] = None,
        existing_metrics: Optional[AnalysisMetrics] = None,
        start_time: Optional[float] = None,
    ) -> VerificationResult:
        t0 = start_time or time.perf_counter()
        metrics = existing_metrics or AnalysisMetrics()
        sm = source_manager or SourceManager()
        diagnostics = existing_diagnostics or DiagnosticCollection(
            include_refuted=self.config.report.include_refuted
        )
        budget = BudgetTracker(max_seconds=self.config.time_budget_seconds)

        # 1. Shared Whole-Program Andersen Points-To Prepass
        with metrics.measure("points_to_prepass") as pm:
            module.rebuild_call_graph()
            pts = AndersenPointsToAnalyzer(module).solve()
            pm.items_analyzed = len(pts.all_locations)

        # 2. Abstract Interpretation Engine
        ai_res: Optional[AbstractInterpResult] = None
        if self.config.abstract_interp.enabled and not budget.is_exceeded():
            with metrics.measure("abstract_interpretation") as pm:
                ai_engine = AbstractInterpreter(
                    config=self.config.abstract_interp,
                    layout=module.type_registry.layout,
                    time_budget_seconds=max(5.0, self.config.time_budget_seconds * 0.35),
                )
                ai_res = ai_engine.analyze(module, points_to=pts)
                diagnostics.extend(ai_res.diagnostics)
                ai_pm = ai_res.metrics.phases.get("abstract_interpretation")
                if ai_pm:
                    pm.steps = ai_pm.steps
                    pm.items_analyzed = ai_pm.items_analyzed

        # 3. Lock-Graph & Static Concurrency Verifier
        lg_res: Optional[LockGraphAnalysisResult] = None
        if self.config.lock_graph.enabled and not budget.is_exceeded():
            with metrics.measure("lock_graph_analysis") as pm:
                lg_engine = LockGraphAnalyzer(self.config.lock_graph)
                lg_res = lg_engine.analyze(module, points_to=pts)
                diagnostics.extend(lg_res.diagnostics)
                pm.items_analyzed = lg_res.lock_graph.graph.edge_count()

        # 4. Symbolic Execution & Custom SMT Solver (+ Hybrid Warning Refutation)
        sym_res: Optional[SymbolicExecResult] = None
        csym_res: Optional[ConcurrentExecResult] = None
        refuted: List[Diagnostic] = []
        if self.config.symbolic.enabled and not budget.is_exceeded():
            with metrics.measure("symbolic_execution") as pm:
                sym_exec = SymbolicExecutor(self.config.symbolic)
                hints = list(ai_res.diagnostics) if ai_res else None
                sym_res = sym_exec.analyze(module, target_hints=hints)
                diagnostics.extend(sym_res.diagnostics)
                pm.queries = sym_res.solver_queries
                pm.items_analyzed = sym_res.paths_explored

                # Refute unconfirmed medium-confidence abstract warnings if unreachable symbolically
                if self.config.symbolic.refute_abstract_warnings and ai_res is not None:
                    for cand in list(diagnostics):
                        if (
                            cand.engine == EngineSource.ABSTRACT_INTERP
                            and cand.confidence in (Confidence.LOW, Confidence.MEDIUM)
                            and cand.category in self._REFUTABLE_CATEGORIES
                            and not budget.is_exceeded()
                        ):
                            is_refuted, cex = sym_exec.verify_warning(module, cand)
                            if is_refuted:
                                refuted.append(cand)
                                diagnostics.mark_refuted(
                                    cand.dedup_key,
                                    reason="Proven unreachable/infeasible by SymbolicExecutor",
                                )
                            elif cex is not None:
                                cand.confidence = Confidence.CONFIRMED
                                cand.corroborated_by.add(EngineSource.SYMBOLIC_EXEC)
                                cand.engine = EngineSource.HYBRID
                                if cand.counterexample is None:
                                    cand.counterexample = cex

            # Run Source-DPOR Concurrent Symbolic Explorer when threads exist
            if module.thread_spawns and not budget.is_exceeded():
                with metrics.measure("concurrent_symbolic_dpor") as pm:
                    dpor = ConcurrentSymbolicExplorer(self.config.symbolic)
                    csym_res = dpor.explore(module)
                    diagnostics.extend(csym_res.diagnostics)
                    pm.queries = csym_res.solver_queries
                    pm.items_analyzed = csym_res.interleavings_explored

        # 5. Dynamic Multi-Threaded IR VM + ShadowHeap + FastTrack/Goodlock + PCT Fuzzer
        dyn_res: Optional[DynamicVerifyResult] = None
        if self.config.dynamic.enabled and not budget.is_exceeded():
            with metrics.measure("dynamic_verification") as pm:
                dyn_verifier = DynamicVerifier(
                    config=self.config.dynamic,
                    verifier_config=self.config,
                    layout=module.type_registry.layout,
                )
                dyn_res = dyn_verifier.verify(module, entry=self.config.dynamic.entry_function)
                diagnostics.extend(dyn_res.diagnostics)
                pm.steps = dyn_res.total_steps
                pm.items_analyzed = dyn_res.runs_executed

        metrics.total_duration_seconds = time.perf_counter() - t0
        return VerificationResult(
            module_name=module.name,
            module=module,
            source_manager=sm,
            diagnostics=diagnostics,
            metrics=metrics,
            compile_result=compile_result,
            points_to=pts,
            abstract_interp=ai_res,
            lock_graph=lg_res,
            symbolic=sym_res,
            concurrent_symbolic=csym_res,
            dynamic=dyn_res,
            refuted_diagnostics=refuted,
        )
