"""Unit tests for memcon_verify.core modules."""

import unittest

from memcon_verify.core.config import AnalysisProfile, VerifierConfig
from memcon_verify.core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Counterexample,
    Diagnostic,
    DiagnosticCollection,
    EngineSource,
    WitnessStep,
)
from memcon_verify.core.graph import (
    DirectedGraph,
    DominatorTree,
    WeakTopologicalOrdering,
    WTOComponent,
)
from memcon_verify.core.source import SourceLocation, SourceManager, SourceSpan
from memcon_verify.core.types import DataLayout, StructField, StructType, TypeRegistry


class TestCoreSourceAndDiagnostics(unittest.TestCase):
    def test_source_snippet_rendering(self) -> None:
        sm = SourceManager()
        code = "int main() {\n    int* p = malloc(16);\n    return 0;\n}\n"
        sf = sm.add_file("leak.c", code)
        self.assertEqual(sf.line_count, 5)
        loc1 = SourceLocation("leak.c", 2, 14, sf.location_to_offset(2, 14))
        loc2 = SourceLocation("leak.c", 2, 24, sf.location_to_offset(2, 24))
        span = SourceSpan(loc1, loc2)
        rendered = sm.render_span(span, label="leaked allocation")
        self.assertIn("malloc(16)", rendered)
        self.assertIn("leaked allocation", rendered)
        self.assertIn("^^^^^^^^^^", rendered)

    def test_diagnostic_dedup_and_fusion(self) -> None:
        loc = SourceLocation("a.c", 10, 5)
        sp = SourceSpan(loc, loc)
        coll = DiagnosticCollection()
        d1 = Diagnostic(
            category=BugCategory.MEMORY_LEAK,
            severity=BugSeverity.MEDIUM,
            confidence=Confidence.MEDIUM,
            engine=EngineSource.ABSTRACT_INTERP,
            message="Allocation may leak",
            function_name="foo",
            span=sp,
        )
        d2 = Diagnostic(
            category=BugCategory.MEMORY_LEAK,
            severity=BugSeverity.HIGH,
            confidence=Confidence.CONFIRMED,
            engine=EngineSource.SYMBOLIC_EXEC,
            message="Allocation confirmed leak",
            function_name="foo",
            span=sp,
            counterexample=Counterexample(inputs={"n": 4}, leaked_bytes=32),
            witness=[WitnessStep(1, "main", "foo", "malloc(32)")],
        )
        coll.add(d1)
        merged = coll.add(d2)
        self.assertEqual(len(coll), 1)
        self.assertEqual(merged.engine, EngineSource.HYBRID)
        self.assertEqual(merged.confidence, Confidence.CONFIRMED)
        self.assertEqual(merged.severity, BugSeverity.HIGH)
        self.assertIsNotNone(merged.counterexample)
        self.assertEqual(len(merged.corroborated_by), 2)


class TestCoreTypesAndConfig(unittest.TestCase):
    def test_struct_layout_alignment(self) -> None:
        reg = TypeRegistry()
        st = reg.get_or_create_struct("Node")
        st.fields = [
            StructField("tag", reg.i8_t),
            StructField("next", reg.ptr_to(st)),
            StructField("flag", reg.i8_t),
        ]
        st.is_complete = True
        st.compute_layout(reg.layout)
        self.assertEqual(st.fields[0].offset_bytes, 0)
        self.assertEqual(st.fields[1].offset_bytes, 8)
        self.assertEqual(st.fields[2].offset_bytes, 16)
        self.assertEqual(st.size_bytes(DataLayout()), 24)

    def test_profiles(self) -> None:
        fast = VerifierConfig.from_profile(AnalysisProfile.FAST)
        exh = VerifierConfig.from_profile(AnalysisProfile.EXHAUSTIVE)
        self.assertFalse(fast.abstract_interp.enable_octagon_domain)
        self.assertTrue(exh.abstract_interp.enable_octagon_domain)
        self.assertGreater(exh.symbolic.max_paths, fast.symbolic.max_paths)


class TestCoreGraphAlgorithms(unittest.TestCase):
    def test_tarjan_and_johnson_cycles(self) -> None:
        g: DirectedGraph[str, str] = DirectedGraph()
        g.add_edge("L1", "L2", "t1")
        g.add_edge("L2", "L1", "t2")
        g.add_edge("L2", "L3", "t1")
        g.add_edge("L3", "L1", "t3")
        sccs = g.tarjan_scc()
        self.assertEqual(len(sccs), 1)
        self.assertEqual(set(sccs[0]), {"L1", "L2", "L3"})
        cycles = g.elementary_cycles(max_cycle_length=5)
        norm = {tuple(sorted(c)) for c in cycles}
        self.assertIn(("L1", "L2"), norm)
        self.assertIn(("L1", "L2", "L3"), norm)

    def test_dominators_and_wto(self) -> None:
        g: DirectedGraph[str, str] = DirectedGraph()
        g.add_edge("entry", "loop_hdr", "")
        g.add_edge("loop_hdr", "body", "")
        g.add_edge("loop_hdr", "exit", "")
        g.add_edge("body", "loop_hdr", "")
        dom = DominatorTree(g, "entry")
        self.assertTrue(dom.dominates("entry", "body"))
        self.assertTrue(dom.dominates("loop_hdr", "body"))
        self.assertFalse(dom.dominates("body", "exit"))
        idf = dom.iterated_dominance_frontier(["body"])
        self.assertIn("loop_hdr", idf)

        wto = WeakTopologicalOrdering(g, "entry")
        heads = wto.heads()
        self.assertIn("loop_hdr", heads)
        flat = wto.flat_order()
        self.assertEqual(flat[0], "entry")
        self.assertTrue(any(isinstance(e, WTOComponent) and e.head == "loop_hdr" for e in wto.elements))


if __name__ == "__main__":
    unittest.main()
