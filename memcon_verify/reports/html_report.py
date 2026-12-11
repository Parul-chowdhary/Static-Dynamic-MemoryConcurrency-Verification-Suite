"""Self-contained interactive offline HTML5 Verification Report generator (zero external APIs)."""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.diagnostics import BugSeverity, Diagnostic, DiagnosticCollection
from ..core.source import SourceManager
from ..core.telemetry import AnalysisMetrics


class HtmlReporter:
    """Generates a standalone single-file HTML report with interactive SVG lock-graph & filtering."""

    @classmethod
    def render(
        cls,
        diagnostics: DiagnosticCollection,
        source_manager: SourceManager,
        metrics: Optional[AnalysisMetrics] = None,
        module_name: str = "<module>",
        lock_nodes: Optional[Sequence[str]] = None,
        lock_edges: Optional[Sequence[Tuple[str, str, str]]] = None,
        lock_cycles: Optional[Sequence[Sequence[str]]] = None,
    ) -> str:
        items = diagnostics.sorted_items()
        counts = diagnostics.summary_counts()
        mem_cnt = len(diagnostics.memory_bugs())
        conc_cnt = len(diagnostics.concurrency_bugs())

        svg_graph = cls._render_lock_graph_svg(
            lock_nodes or [],
            lock_edges or [],
            lock_cycles or [],
        )
        cards_html = cls._render_diagnostic_cards(items, source_manager)
        metrics_rows = cls._render_metrics_rows(metrics)

        escaped_mod = html.escape(module_name)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MemConVerify Report — {escaped_mod}</title>
<style>
:root {{
  --bg: #0f172a; --panel: #1e293b; --panel-alt: #0b1220; --text: #e2e8f0;
  --muted: #94a3b8; --border: #334155; --accent: #38bdf8;
  --crit: #ef4444; --high: #f97316; --med: #eab308; --low: #06b6d4; --ok: #22c55e;
}}
body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; background: var(--bg); color: var(--text); }}
.container {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}
.header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
.header h1 {{ margin: 0; font-size: 22px; color: var(--accent); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
.kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
.panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
input, select {{ background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
.diag-card {{ background: var(--panel-alt); border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 8px; padding: 14px; margin-bottom: 12px; }}
.diag-card.sev-critical {{ border-left-color: var(--crit); }}
.diag-card.sev-high {{ border-left-color: var(--high); }}
.diag-card.sev-medium {{ border-left-color: var(--med); }}
.diag-card.sev-low {{ border-left-color: var(--low); }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-right: 6px; background: #334155; }}
.badge.sev-critical {{ background: rgba(239,68,68,.2); color: #fca5a5; }}
.badge.sev-high {{ background: rgba(249,115,22,.2); color: #fdba74; }}
.badge.sev-medium {{ background: rgba(234,179,8,.2); color: #fde047; }}
.badge.sev-low {{ background: rgba(6,182,212,.2); color: #67e8f9; }}
pre {{ background: #020617; border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow-x: auto; font-size: 12px; line-height: 1.45; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); }}
details summary {{ cursor: pointer; color: var(--accent); font-size: 13px; margin-top: 8px; }}
.remediation {{ color: #86efac; font-size: 13px; margin-top: 8px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>MemConVerify Verification Report</h1>
      <div style="color:var(--muted);font-size:13px;">Target Module: <code>{escaped_mod}</code> | Zero-External-API Offline Engine</div>
    </div>
    <div style="font-size:13px;color:var(--muted);">Static Abstract Interp + Custom SMT/Symbolic + Lock-Graph + Dynamic IR VM</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Total Findings</div><div class="val">{counts.get("total", 0)}</div></div>
    <div class="kpi"><div class="label">Memory Defects</div><div class="val" style="color:var(--high)">{mem_cnt}</div></div>
    <div class="kpi"><div class="label">Concurrency Bugs</div><div class="val" style="color:var(--crit)">{conc_cnt}</div></div>
    <div class="kpi"><div class="label">Critical / High</div><div class="val">{counts.get("critical", 0) + counts.get("high", 0)}</div></div>
    <div class="kpi"><div class="label">Lock Graph Edges</div><div class="val">{len(lock_edges or [])}</div></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;">Interactive Lock-Order Graph</h2>
    {svg_graph}
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;">Detected Defects</h2>
    <div class="toolbar">
      <input id="q" type="text" placeholder="Search message, function, CWE..." oninput="filterCards()" />
      <select id="sev" onchange="filterCards()">
        <option value="">All Severities</option>
        <option value="critical">Critical</option>
        <option value="high">High</option>
        <option value="medium">Medium</option>
        <option value="low">Low</option>
      </select>
      <select id="dom" onchange="filterCards()">
        <option value="">All Domains</option>
        <option value="memory">Memory Leaks & Safety</option>
        <option value="concurrency">Concurrency & Locks</option>
      </select>
    </div>
    <div id="cards">{cards_html}</div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;">Engine Phase Metrics</h2>
    <table>
      <thead><tr><th>Engine / Phase</th><th>Duration (s)</th><th>Steps</th><th>Items</th><th>Solver Queries</th></tr></thead>
      <tbody>{metrics_rows}</tbody>
    </table>
  </div>
</div>
<script>
function filterCards() {{
  var q = document.getElementById('q').value.toLowerCase();
  var sev = document.getElementById('sev').value;
  var dom = document.getElementById('dom').value;
  var cards = document.querySelectorAll('.diag-card');
  for (var i = 0; i < cards.length; i++) {{
    var c = cards[i];
    var okQ = !q || c.dataset.text.indexOf(q) !== -1;
    var okS = !sev || c.dataset.sev === sev;
    var okD = !dom || c.dataset.dom === dom;
    c.style.display = (okQ && okS && okD) ? '' : 'none';
  }}
}}
</script>
</body>
</html>"""

    @classmethod
    def _render_diagnostic_cards(cls, items: Sequence[Diagnostic], sm: SourceManager) -> str:
        if not items:
            return '<div style="color:var(--ok);padding:12px;">No memory or concurrency defects reported.</div>'
        parts: List[str] = []
        for idx, d in enumerate(items, start=1):
            dom = "memory" if d.category.is_memory_bug else ("concurrency" if d.category.is_concurrency_bug else "other")
            search_blob = html.escape(f"{d.category.value} {d.category.cwe_id} {d.function_name} {d.message}".lower())
            engines = ", ".join(sorted(e.value for e in d.corroborated_by))
            snippet = ""
            if d.span is not None:
                raw_snip = sm.render_span(d.span, context_before=1, context_after=1, label=d.category.value, use_color=False)
                if raw_snip:
                    snippet = f"<pre>{html.escape(raw_snip)}</pre>"
            witness_html = ""
            if d.witness:
                rows = "".join(
                    f"<li><code>[{html.escape(w.thread_id)}] {html.escape(w.function_name)}</code>: {html.escape(w.description)}</li>"
                    for w in d.witness[:16]
                )
                witness_html = f"<details><summary>Witness Trace ({len(d.witness)} steps)</summary><ol>{rows}</ol></details>"
            ce_html = ""
            if d.counterexample is not None:
                ce_json = html.escape(json.dumps(d.counterexample.to_dict(), indent=2))
                ce_html = f"<details><summary>Counterexample / Concrete Inputs</summary><pre>{ce_json}</pre></details>"
            rem = f'<div class="remediation"><strong>Remediation:</strong> {html.escape(d.remediation)}</div>' if d.remediation else ""
            parts.append(
                f'<div class="diag-card sev-{d.severity.value}" data-sev="{d.severity.value}" data-dom="{dom}" data-text="{search_blob}">'
                f'<div><span class="badge sev-{d.severity.value}">{d.severity.value.upper()}</span>'
                f'<span class="badge">{html.escape(d.category.value)}</span>'
                f'<span class="badge">{html.escape(d.category.cwe_id)}</span>'
                f'<span class="badge">{html.escape(d.confidence.value)}</span>'
                f'<span style="color:var(--muted);font-size:12px;">#{idx} in <code>{html.escape(d.function_name)}</code> | {html.escape(engines)}</span></div>'
                f'<div style="margin-top:8px;font-size:14px;">{html.escape(d.message)}</div>'
                f'{snippet}{ce_html}{witness_html}{rem}'
                f"</div>"
            )
        return "\n".join(parts)

    @classmethod
    def _render_lock_graph_svg(
        cls,
        nodes: Sequence[str],
        edges: Sequence[Tuple[str, str, str]],
        cycles: Sequence[Sequence[str]],
    ) -> str:
        if not nodes:
            return '<div style="color:var(--muted);font-size:13px;">No lock-order dependencies recorded.</div>'
        w, h = 760, 280
        cx, cy = w / 2.0, h / 2.0
        r = min(w, h) * 0.36
        n = len(nodes)
        pos: Dict[str, Tuple[float, float]] = {}
        for idx, name in enumerate(nodes):
            ang = (2.0 * math.pi * idx / max(1, n)) - math.pi / 2.0
            pos[name] = (cx + r * math.cos(ang), cy + r * math.sin(ang))

        cycle_edges = set()
        for cyc in cycles:
            if len(cyc) >= 2:
                for i in range(len(cyc)):
                    cycle_edges.add((cyc[i], cyc[(i + 1) % len(cyc)]))
            elif len(cyc) == 1:
                cycle_edges.add((cyc[0], cyc[0]))

        svg_parts = [
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-height:300px;background:#020617;border-radius:8px;border:1px solid #334155;">',
            '<defs>'
            '<marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/></marker>'
            '<marker id="arrow-red" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#ef4444"/></marker>'
            "</defs>",
        ]
        for u, v, lbl in edges:
            if u not in pos or v not in pos:
                continue
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            is_cyc = (u, v) in cycle_edges
            stroke = "#ef4444" if is_cyc else "#64748b"
            marker = "url(#arrow-red)" if is_cyc else "url(#arrow)"
            sw = "2.5" if is_cyc else "1.5"
            if u == v:
                svg_parts.append(
                    f'<path d="M {x1:.1f} {y1-16:.1f} C {x1-35:.1f} {y1-55:.1f}, {x1+35:.1f} {y1-55:.1f}, {x1+6:.1f} {y1-16:.1f}" '
                    f'fill="none" stroke="{stroke}" stroke-width="{sw}" marker-end="{marker}"><title>{html.escape(lbl)}</title></path>'
                )
            else:
                mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                dx, dy = x2 - x1, y2 - y1
                dist = max(1.0, math.hypot(dx, dy))
                nx, ny = -dy / dist * 16.0, dx / dist * 16.0
                ex, ey = x2 - (dx / dist) * 20.0, y2 - (dy / dist) * 20.0
                sx, sy = x1 + (dx / dist) * 20.0, y1 + (dy / dist) * 20.0
                svg_parts.append(
                    f'<path d="M {sx:.1f} {sy:.1f} Q {mx + nx:.1f} {my + ny:.1f} {ex:.1f} {ey:.1f}" '
                    f'fill="none" stroke="{stroke}" stroke-width="{sw}" marker-end="{marker}"><title>{html.escape(lbl)}</title></path>'
                )

        for name, (x, y) in pos.items():
            in_cyc = any(name in cyc for cyc in cycles)
            fill = "#450a0a" if in_cyc else "#1e293b"
            border = "#ef4444" if in_cyc else "#38bdf8"
            short = html.escape(name if len(name) <= 18 else name[:15] + "...")
            svg_parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="18" fill="{fill}" stroke="{border}" stroke-width="2" />'
                f'<text x="{x:.1f}" y="{y + 32:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11">{short}</text>'
            )
        svg_parts.append("</svg>")
        return "\n".join(svg_parts)

    @staticmethod
    def _render_metrics_rows(metrics: Optional[AnalysisMetrics]) -> str:
        if metrics is None or not metrics.phases:
            return '<tr><td colspan="5" style="color:var(--muted)">No phase metrics collected</td></tr>'
        rows: List[str] = []
        for pname, pm in metrics.phases.items():
            rows.append(
                f"<tr><td><code>{html.escape(pname)}</code></td><td>{pm.duration_seconds:.4f}</td>"
                f"<td>{pm.steps}</td><td>{pm.items_analyzed}</td><td>{pm.queries}</td></tr>"
            )
        return "\n".join(rows)
