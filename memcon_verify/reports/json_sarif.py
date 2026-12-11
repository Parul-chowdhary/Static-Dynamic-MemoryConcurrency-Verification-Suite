"""JSON and SARIF 2.1.0 structured output exporters."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..core.diagnostics import BugSeverity, Diagnostic, DiagnosticCollection
from ..core.telemetry import AnalysisMetrics


class JsonReporter:
    """Exports verification findings, lock graphs, and metrics as structured JSON."""

    @staticmethod
    def to_dict(
        diagnostics: DiagnosticCollection,
        metrics: Optional[AnalysisMetrics] = None,
        module_name: str = "<module>",
        extra_sections: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "tool": "MemConVerify",
            "version": "1.0.0",
            "module": module_name,
            "summary": diagnostics.summary_counts(),
            "diagnostics": [d.to_dict() for d in diagnostics.sorted_items()],
        }
        if metrics is not None:
            payload["metrics"] = metrics.to_dict()
        if extra_sections:
            payload.update(extra_sections)
        return payload

    @classmethod
    def render(
        cls,
        diagnostics: DiagnosticCollection,
        metrics: Optional[AnalysisMetrics] = None,
        module_name: str = "<module>",
        extra_sections: Optional[Dict[str, Any]] = None,
        indent: int = 2,
    ) -> str:
        return json.dumps(
            cls.to_dict(diagnostics, metrics=metrics, module_name=module_name, extra_sections=extra_sections),
            indent=indent,
        )


class SarifReporter:
    """Exports findings in standard OASIS SARIF 2.1.0 format."""

    _SARIF_LEVEL = {
        BugSeverity.CRITICAL: "error",
        BugSeverity.HIGH: "error",
        BugSeverity.MEDIUM: "warning",
        BugSeverity.LOW: "note",
        BugSeverity.INFO: "none",
    }

    @classmethod
    def to_sarif(
        cls,
        diagnostics: DiagnosticCollection,
        module_name: str = "<module>",
    ) -> Dict[str, Any]:
        rules_by_id: Dict[str, Dict[str, Any]] = {}
        results: List[Dict[str, Any]] = []

        for diag in diagnostics.sorted_items():
            if diag.rule_id not in rules_by_id:
                rules_by_id[diag.rule_id] = {
                    "id": diag.rule_id,
                    "name": diag.category.value,
                    "shortDescription": {"text": f"{diag.category.value} ({diag.category.cwe_id})"},
                    "help": {"text": diag.remediation or diag.message},
                    "properties": {"tags": [diag.category.cwe_id, "memory" if diag.category.is_memory_bug else "concurrency"]},
                }

            result_obj: Dict[str, Any] = {
                "ruleId": diag.rule_id,
                "level": cls._SARIF_LEVEL.get(diag.severity, "warning"),
                "message": {"text": diag.message},
                "properties": {
                    "confidence": diag.confidence.value,
                    "engine": diag.engine.value,
                    "corroborated_by": sorted(e.value for e in diag.corroborated_by),
                    "function": diag.function_name,
                },
            }

            if diag.span is not None:
                result_obj["locations"] = [cls._physical_loc(diag.span, module_name)]

            if diag.secondary_spans:
                result_obj["relatedLocations"] = [
                    {
                        "id": idx + 1,
                        "message": {"text": lbl},
                        **cls._physical_loc(sp, module_name),
                    }
                    for idx, (lbl, sp) in enumerate(diag.secondary_spans)
                ]

            if diag.witness:
                thread_flows = []
                for step in diag.witness:
                    loc_entry: Dict[str, Any] = {
                        "location": {
                            "message": {"text": f"[{step.thread_id}] {step.function_name}: {step.description}"}
                        }
                    }
                    if step.span is not None:
                        loc_entry["location"].update(cls._physical_loc(step.span, module_name))
                    thread_flows.append(loc_entry)
                result_obj["codeFlows"] = [{"threadFlows": [{"locations": thread_flows}]}]

            results.append(result_obj)

        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "MemConVerify",
                            "version": "1.0.0",
                            "informationUri": "urn:memconverify:local",
                            "rules": list(rules_by_id.values()),
                        }
                    },
                    "results": results,
                }
            ],
        }

    @staticmethod
    def _physical_loc(span: Any, fallback_uri: str) -> Dict[str, Any]:
        return {
            "physicalLocation": {
                "artifactLocation": {"uri": span.file_id or fallback_uri},
                "region": {
                    "startLine": max(1, span.start.line),
                    "startColumn": max(1, span.start.column),
                    "endLine": max(1, span.end.line),
                    "endColumn": max(1, span.end.column),
                },
            }
        }

    @classmethod
    def render(cls, diagnostics: DiagnosticCollection, module_name: str = "<module>") -> str:
        return json.dumps(cls.to_sarif(diagnostics, module_name=module_name), indent=2)
