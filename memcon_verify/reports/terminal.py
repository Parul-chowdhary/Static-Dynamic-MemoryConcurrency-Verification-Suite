"""Rich ANSI-colorized Terminal Diagnostic Formatter with witness traces and lock cycles."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..core.config import ReportConfig
from ..core.diagnostics import (
    BugSeverity,
    Confidence,
    Diagnostic,
    DiagnosticCollection,
)
from ..core.source import SourceManager
from ..core.telemetry import AnalysisMetrics


class TerminalReporter:
    """Formats diagnostics, witness traces, lock cycles, and metrics for terminal output."""

    _SEV_COLOR = {
        BugSeverity.CRITICAL: "\033[41;97;1m",
        BugSeverity.HIGH: "\033[31;1m",
        BugSeverity.MEDIUM: "\033[33;1m",
        BugSeverity.LOW: "\033[36m",
        BugSeverity.INFO: "\033[37m",
    }
    _RESET = "\033[0m"
    _BOLD = "\033[1m"
    _DIM = "\033[2m"
    _GREEN = "\033[32;1m"
    _MAGENTA = "\033[35;1m"

    def __init__(self, config: Optional[ReportConfig] = None) -> None:
        self.config = config or ReportConfig()

    def _c(self, code: str, text: str) -> str:
        if not self.config.use_color:
            return text
        return f"{code}{text}{self._RESET}"

    def render(
        self,
        diagnostics: DiagnosticCollection,
        source_manager: SourceManager,
        metrics: Optional[AnalysisMetrics] = None,
        module_name: str = "<module>",
    ) -> str:
        lines: List[str] = []
        items = diagnostics.sorted_items()[: self.config.max_diagnostics]
        counts = diagnostics.summary_counts()

        banner = f"MemConVerify Static & Dynamic Verification Report: {module_name}"
        lines.append(self._c(self._BOLD, "=" * len(banner)))
        lines.append(self._c(self._BOLD, banner))
        lines.append(self._c(self._BOLD, "=" * len(banner)))

        if not items:
            lines.append(self._c(self._GREEN, "PASS: No memory leaks, memory safety defects, or concurrency bugs detected."))
        else:
            mem_cnt = len(diagnostics.memory_bugs())
            conc_cnt = len(diagnostics.concurrency_bugs())
            lines.append(
                f"Total findings: {counts.get('total', 0)} "
                f"(memory={mem_cnt}, concurrency={conc_cnt}, "
                f"critical={counts.get('critical', 0)}, "
                f"high={counts.get('high', 0)}, "
                f"medium={counts.get('medium', 0)}, "
                f"low={counts.get('low', 0)})"
            )
            lines.append("")
            for idx, diag in enumerate(items, start=1):
                lines.append(self._render_single(idx, diag, source_manager))
                lines.append("")

        if metrics is not None:
            lines.append(self._render_metrics(metrics))

        return "\n".join(lines)

    def _render_single(self, index: int, diag: Diagnostic, sm: SourceManager) -> str:
        out: List[str] = []
        sev_lbl = f"[{diag.severity.value.upper()}]"
        sev_colored = self._c(self._SEV_COLOR.get(diag.severity, ""), sev_lbl)
        conf_badge = f"({diag.confidence.value})"
        engines = ", ".join(sorted(e.value for e in diag.corroborated_by))
        header = (
            f"#{index} {sev_colored} {self._c(self._BOLD, diag.category.value)} "
            f"[{diag.category.cwe_id}] {conf_badge} in `{diag.function_name}`"
        )
        out.append(header)
        out.append(f"   {diag.message}")
        out.append(self._c(self._DIM, f"   Rule: {diag.rule_id} | Engines: {engines}"))

        if diag.span is not None:
            snippet = sm.render_span(
                diag.span,
                context_before=1,
                context_after=1,
                label=diag.category.value,
                use_color=self.config.use_color,
            )
            if snippet:
                for sl in snippet.splitlines():
                    out.append(f"   {sl}")

        for sec_label, sec_span in diag.secondary_spans:
            out.append(f"   {self._c(self._MAGENTA, 'note:')} {sec_label} at {sec_span.format_short()}")
            sec_snip = sm.render_span(
                sec_span,
                context_before=0,
                context_after=0,
                label=sec_label,
                use_color=self.config.use_color,
            )
            if sec_snip:
                for sl in sec_snip.splitlines():
                    out.append(f"     {sl}")

        if self.config.include_counterexamples and diag.counterexample is not None:
            ce = diag.counterexample
            out.append(self._c(self._BOLD, "   Counterexample / Witness Data:"))
            if ce.inputs:
                kvs = ", ".join(f"{k}={v}" for k, v in sorted(ce.inputs.items()))
                out.append(f"     Inputs: {kvs}")
            if ce.lock_cycle:
                cycle_str = " -> ".join(ce.lock_cycle + [ce.lock_cycle[0]])
                out.append(f"     Lock Cycle: {cycle_str}")
            if ce.leaked_bytes is not None:
                out.append(f"     Leaked Bytes: {ce.leaked_bytes}")
            if ce.path_condition:
                out.append(f"     Path Condition: {ce.path_condition}")
            if ce.thread_schedule:
                sched = ", ".join(f"{t}@{s}" for t, s in ce.thread_schedule[:12])
                out.append(f"     Thread Schedule: [{sched}]")

        if self.config.include_witness_traces and diag.witness:
            out.append(self._c(self._BOLD, "   Execution Witness Trace:"))
            for step in diag.witness[:20]:
                loc_str = f" ({step.span.format_short()})" if step.span else ""
                locks = f" locks={list(step.lockset)}" if step.lockset else ""
                out.append(
                    f"     [{step.step_index}] [thr:{step.thread_id}] {step.function_name}: "
                    f"{step.description}{loc_str}{locks}"
                )
            if len(diag.witness) > 20:
                out.append(f"     ... ({len(diag.witness) - 20} more steps)")

        if diag.remediation:
            out.append(self._c(self._GREEN, f"   Remediation: {diag.remediation}"))
        return "\n".join(out)

    def _render_metrics(self, metrics: AnalysisMetrics) -> str:
        lines = [self._c(self._BOLD, "--- Verification Engine Metrics ---")]
        lines.append(f"Total elapsed: {metrics.total_duration_seconds:.4f}s")
        for pname, pm in metrics.phases.items():
            lines.append(
                f"  - {pname:<24} time={pm.duration_seconds:.4f}s "
                f"steps={pm.steps} items={pm.items_analyzed} queries={pm.queries}"
            )
        return "\n".join(lines)
