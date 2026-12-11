"""End-to-end tests for VerificationSuite pipeline, multi-engine fusion, reports, and CLI."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from memcon_verify.cli import main as cli_main
from memcon_verify.core.config import AnalysisProfile, VerifierConfig
from memcon_verify.core.diagnostics import BugCategory, Confidence, EngineSource
from memcon_verify.pipeline import VerificationSuite


class TestPipelineAndReports(unittest.TestCase):
    def test_cross_engine_hybrid_corroboration_and_reports(self) -> None:
        code = """
#include <stdlib.h>
#include <verifier.h>

int process_item(int flag) {
    int* buf = (int*)malloc(sizeof(int) * 4);
    if (buf == NULL) {
        return -1;
    }
    buf[0] = 10;
    if (flag == 7) {
        /* Leak on early return */
        return -2;
    }
    free(buf);
    return 0;
}

int main() {
    int f = __VERIFIER_nondet_int();
    return process_item(f);
}
"""
        suite = VerificationSuite.with_profile(AnalysisProfile.BALANCED)
        res = suite.verify_source(code, "hybrid_leak.c")
        leaks = res.diagnostics.filter_by_category(BugCategory.MEMORY_LEAK) + res.diagnostics.filter_by_category(
            BugCategory.POTENTIAL_MEMORY_LEAK
        )
        self.assertGreaterEqual(len(leaks), 1)
        # Should be confirmed & corroborated by multiple engines
        self.assertTrue(any(d.confidence == Confidence.CONFIRMED for d in leaks))
        self.assertTrue(any(len(d.corroborated_by) >= 2 for d in leaks))

        term = res.render_terminal(use_color=False)
        self.assertIn("MemConVerify", term)
        self.assertIn("memory_leak", term)

        parsed_json = json.loads(res.render_json())
        self.assertEqual(parsed_json["tool"], "MemConVerify")
        self.assertGreaterEqual(len(parsed_json["diagnostics"]), 1)

        sarif = json.loads(res.render_sarif())
        self.assertEqual(sarif["version"], "2.1.0")
        self.assertGreaterEqual(len(sarif["runs"][0]["results"]), 1)

        html_doc = res.render_html()
        self.assertIn("MemConVerify Verification Report", html_doc)
        self.assertNotIn("https://", html_doc)
        self.assertNotIn("http://", html_doc)

    def test_symbolic_refutation_of_unreachable_warning(self) -> None:
        code = """
#include <stdlib.h>
int unreachable_bug(int x) {
    int* p = (int*)malloc(sizeof(int) * 2);
    if (p == NULL) return 0;
    if (x > 10 && x < 5) {
        /* Mathematically unreachable branch */
        free(p);
        *p = 99;
    }
    free(p);
    return 0;
}
"""
        cfg = VerifierConfig.from_profile(AnalysisProfile.BALANCED)
        cfg.dynamic.enabled = False
        res = VerificationSuite(cfg).verify_source(code, "refute.c")
        uafs = res.diagnostics.filter_by_category(BugCategory.USE_AFTER_FREE)
        self.assertEqual(uafs, [])

    def test_cli_verify_dump_ir_and_self_test(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["self-test"])
        self.assertEqual(rc, 0)
        self.assertIn("memory_leak", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "sample.sc"
            html_path = Path(tmp) / "out.html"
            sarif_path = Path(tmp) / "out.sarif"
            json_path = Path(tmp) / "out.json"
            src_path.write_text(
                """
#include <pthread.h>
pthread_mutex_t m1;
pthread_mutex_t m2;
void* t1(void* a) {
    pthread_mutex_lock(&m1);
    pthread_mutex_lock(&m2);
    pthread_mutex_unlock(&m2);
    pthread_mutex_unlock(&m1);
    return 0;
}
void* t2(void* a) {
    pthread_mutex_lock(&m2);
    pthread_mutex_lock(&m1);
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m2);
    return 0;
}
int main() {
    pthread_t a;
    pthread_t b;
    pthread_create(&a, 0, t1, 0);
    pthread_create(&b, 0, t2, 0);
    pthread_join(a, 0);
    pthread_join(b, 0);
    return 0;
}
""",
                encoding="utf-8",
            )
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_v = cli_main(
                    [
                        "verify",
                        str(src_path),
                        "--no-color",
                        "--html",
                        str(html_path),
                        "--sarif",
                        str(sarif_path),
                        "--json",
                        str(json_path),
                        "--fail-on-bug",
                    ]
                )
            self.assertEqual(rc_v, 2)
            self.assertTrue(html_path.is_file())
            self.assertIn("<svg", html_path.read_text(encoding="utf-8"))
            self.assertTrue(sarif_path.is_file())
            self.assertTrue(json_path.is_file())


if __name__ == "__main__":
    unittest.main()
