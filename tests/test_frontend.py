"""Unit and integration tests for Custom IR & Compiler Frontend."""

import unittest

from memcon_verify.frontend import IRPrinter, IRVerifier, LoopInfoPass, compile_source
from memcon_verify.frontend.ir import IROpcode


class TestFrontendCompiler(unittest.TestCase):
    def test_preprocessor_macros_and_conditionals(self) -> None:
        code = """
#include <stdlib.h>
#include <stdint.h>
#define BUF_SIZE 64
#define DOUBLE(x) ((x) * 2)
#if BUF_SIZE > 32
int allocate_buf(int n) {
    void* p = malloc(DOUBLE(n));
    if (p == NULL) return -1;
    free(p);
    return 0;
}
#endif
"""
        res = compile_source(code, "macro_test.c")
        self.assertEqual(res.diagnostics, [])
        self.assertEqual(res.ir_verification_errors, [])
        fn = res.module.get_function("allocate_buf")
        self.assertIsNotNone(fn)
        assert fn is not None
        opcodes = [ins.opcode for _, ins in fn.all_instructions()]
        self.assertIn(IROpcode.MALLOC, opcodes)
        self.assertIn(IROpcode.FREE, opcodes)

    def test_ssa_mem2reg_and_loops(self) -> None:
        code = """
int sum_upto(int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) {
        acc += i;
    }
    return acc;
}
"""
        res = compile_source(code, "loop.c")
        self.assertEqual(res.diagnostics, [])
        self.assertEqual(res.ir_verification_errors, [])
        fn = res.module.get_function("sum_upto")
        assert fn is not None
        opcodes = [ins.opcode for _, ins in fn.all_instructions()]
        self.assertIn(IROpcode.PHI, opcodes)
        loops = LoopInfoPass.analyze_function(fn)
        self.assertEqual(len(loops), 1)

    def test_structs_pointers_concurrency_lowering(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>
#include <stdatomic.h>

typedef struct SharedNode {
    pthread_mutex_t lock;
    atomic_int count;
    int* data;
} SharedNode;

void* worker(void* arg) {
    SharedNode* node = (SharedNode*)arg;
    pthread_mutex_lock(&node->lock);
    atomic_fetch_add(&node->count, 1);
    node->data[0] = 42;
    pthread_mutex_unlock(&node->lock);
    return NULL;
}

int main() {
    SharedNode* n = (SharedNode*)malloc(sizeof(SharedNode));
    n->data = (int*)malloc(sizeof(int) * 4);
    pthread_mutex_init(&n->lock, NULL);
    pthread_t th;
    pthread_create(&th, NULL, worker, (void*)n);
    pthread_join(th, NULL);
    pthread_mutex_destroy(&n->lock);
    free(n->data);
    free(n);
    return 0;
}
"""
        res = compile_source(code, "concurrent_node.c")
        self.assertEqual(res.diagnostics, [], f"Diagnostics: {[d.message for d in res.diagnostics]}")
        self.assertEqual(res.ir_verification_errors, [])
        text = IRPrinter.print_module(res.module)
        self.assertIn("mutex_lock", text)
        self.assertIn("atomic_rmw", text)
        self.assertIn("thread_spawn", text)
        self.assertIn("[thread_entry]", text)
        worker_fn = res.module.get_function("worker")
        assert worker_fn is not None
        self.assertTrue(worker_fn.is_thread_entry)

    def test_switch_goto_and_sccp_constant_folding(self) -> None:
        code = """
int dispatch(int code) {
    int out = 0;
    int c = 2 + 3;
    switch (code) {
        case 1:
            out = c * 10;
            break;
        case 2:
            out = 99;
            goto done;
        default:
            out = -1;
            break;
    }
done:
    return out;
}
"""
        res = compile_source(code, "switch_goto.c")
        self.assertEqual(res.diagnostics, [])
        self.assertEqual(res.ir_verification_errors, [])
        fn = res.module.get_function("dispatch")
        assert fn is not None
        opcodes = [ins.opcode for _, ins in fn.all_instructions()]
        self.assertIn(IROpcode.SWITCH, opcodes)
        # Constant 2 + 3 and 5 * 10 should be folded away by SCCP
        ir_txt = IRPrinter.print_module(res.module)
        self.assertIn("50", ir_txt)


if __name__ == "__main__":
    unittest.main()
