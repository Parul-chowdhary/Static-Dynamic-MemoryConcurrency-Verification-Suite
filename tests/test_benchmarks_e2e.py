"""End-to-end verification tests across all 9 systems benchmarks."""

import unittest

from benchmarks import BENCHMARKS
from memcon_verify.core.config import AnalysisProfile, VerifierConfig
from memcon_verify.pipeline import VerificationSuite


class TestBenchmarksEndToEnd(unittest.TestCase):
    def test_all_systems_benchmarks(self) -> None:
        cfg = VerifierConfig.from_profile(AnalysisProfile.BALANCED)
        # Keep test execution deterministic and fast while exercising all 4 engines
        cfg.dynamic.pct_num_runs = 4
        cfg.dynamic.fuzz_iterations = 8
        suite = VerificationSuite(cfg)

        for bm in BENCHMARKS:
            with self.subTest(benchmark=bm.name):
                res = suite.verify_source(bm.load_source(), file_id=bm.filename)
                found_cats = {d.category for d in res.diagnostics}
                if bm.expect_clean:
                    self.assertEqual(
                        list(res.diagnostics),
                        [],
                        f"False positive in clean benchmark {bm.name}: "
                        f"{[(d.category.value, d.engine.value, d.message) for d in res.diagnostics]}",
                    )
                else:
                    missing = bm.expected_categories - found_cats
                    self.assertEqual(
                        missing,
                        set(),
                        f"Benchmark {bm.name} missed expected categories {missing}; "
                        f"found={sorted(c.value for c in found_cats)}",
                    )


if __name__ == "__main__":
    unittest.main()
