"""Extended tests for IR round-trip parser, AST pretty-printer, metrics, and Andersen points-to."""

import unittest

from memcon_verify.frontend import (
    ASTPrettyPrinter,
    AndersenPointsToAnalyzer,
    ComplexityVisitor,
    IRPrinter,
    IRTextParser,
    IRVerifier,
    compile_source,
)


class TestFrontendExtended(unittest.TestCase):
    def test_ir_text_roundtrip(self) -> None:
        code = """
int max_val(int a, int b) {
    if (a > b) {
        return a;
    } else {
        return b;
    }
}
"""
        res = compile_source(code, "max.c")
        self.assertTrue(res.ok)
        ir_text = IRPrinter.print_module(res.module)
        reparsed = IRTextParser("max_roundtrip").parse(ir_text)
        errs = IRVerifier.verify_module(reparsed)
        self.assertEqual(errs, [])
        fn = reparsed.get_function("max_val")
        self.assertIsNotNone(fn)

    def test_ast_pretty_printer_and_complexity(self) -> None:
        code = """
#include <stdlib.h>
int check(int n) {
    int* buf = (int*)malloc(sizeof(int) * 4);
    if (n > 0 && n < 10) {
        buf[0] = n;
    } else {
        free(buf);
        return -1;
    }
    free(buf);
    return 0;
}
"""
        res = compile_source(code, "metrics.c")
        self.assertTrue(res.ok)
        pretty = ASTPrettyPrinter().format_unit(res.ast)
        self.assertIn("malloc", pretty)
        self.assertIn("free", pretty)
        metrics = ComplexityVisitor().analyze_unit(res.ast)
        self.assertIn("check", metrics)
        self.assertEqual(metrics["check"].alloc_call_count, 1)
        self.assertEqual(metrics["check"].free_call_count, 2)
        self.assertGreaterEqual(metrics["check"].cyclomatic_complexity, 3)

    def test_andersen_points_to_and_thread_escape(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Box {
    pthread_mutex_t mu;
    int value;
} Box;

void* runner(void* arg) {
    Box* b = (Box*)arg;
    pthread_mutex_lock(&b->mu);
    b->value += 1;
    pthread_mutex_unlock(&b->mu);
    return NULL;
}

int main() {
    Box* shared_box = (Box*)malloc(sizeof(Box));
    Box* local_box = (Box*)malloc(sizeof(Box));
    local_box->value = 5;
    pthread_t t;
    pthread_create(&t, NULL, runner, (void*)shared_box);
    pthread_join(t, NULL);
    free(local_box);
    free(shared_box);
    return 0;
}
"""
        res = compile_source(code, "pts.c")
        self.assertTrue(res.ok, f"Errors: {res.diagnostics} {res.ir_verification_errors}")
        pts = AndersenPointsToAnalyzer(res.module).solve()
        escaped_ids = {loc.loc_id for loc in pts.escaped_locations}
        # shared_box escaped via pthread_create; local_box did not!
        self.assertGreaterEqual(len(escaped_ids), 1)
        runner_fn = res.module.get_function("runner")
        assert runner_fn is not None
        arg_pts = pts.points_to_reg("runner", runner_fn.parameters[0].register)
        self.assertTrue(any("heap:main#" in loc.loc_id for loc in arg_pts))


if __name__ == "__main__":
    unittest.main()
