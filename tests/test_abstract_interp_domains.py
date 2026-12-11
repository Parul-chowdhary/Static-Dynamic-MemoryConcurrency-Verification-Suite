"""Comprehensive unit and soundness-property tests for all abstract interpretation domains."""

from __future__ import annotations

import unittest

from memcon_verify.abstract_interp import (
    AtomicPubState,
    BitmaskDomain,
    BitmaskSignInterval,
    Cardinality,
    ConcurrencyDomain,
    CongruenceDomain,
    EscapeState,
    FlatDomain,
    FunctionalEnv,
    HeapDomain,
    InitState,
    Interval,
    LockHoldInfo,
    LockMode,
    LocksetDomain,
    MaySetDomain,
    MustSetDomain,
    NEG_INF,
    Nullability,
    OctagonDomain,
    OverflowStatus,
    OwnershipState,
    POS_INF,
    AbstractMemValue,
    AbstractPtr,
    PtrTarget,
    ReducedProductDomain,
    SignBits,
    SignDomain,
    StridedInterval,
    TernaryTruth,
    ThreadLifecycle,
    TracePartitionDomain,
    TypestateFlag,
    extended_gcd,
)
from memcon_verify.core.diagnostics import BugCategory
from memcon_verify.core.types import IntType, LockKind
from memcon_verify.frontend.ir import IROpcode, MemoryOrder
from memcon_verify.frontend.points_to_prepass import MemoryRegionKind


class TestLatticeCombinators(unittest.TestCase):
    def test_flat_may_must_lattices(self) -> None:
        b = FlatDomain.bottom()
        t = FlatDomain.top()
        c1 = FlatDomain.const(10)
        c2 = FlatDomain.const(20)

        self.assertTrue(b.leq(c1) and c1.leq(t))
        self.assertEqual(c1.join(c2), t)
        self.assertEqual(c1.meet(c2), b)
        self.assertEqual(c1.widen(c1), c1)
        self.assertEqual(t.narrow(c1), c1)

        m1 = MaySetDomain.singleton("a")
        m2 = MaySetDomain.singleton("b")
        self.assertEqual(m1.join(m2).items, frozenset({"a", "b"}))
        self.assertTrue(m1.meet(m2).is_bottom())

        mu1 = MustSetDomain.of(["l1", "l2"])
        mu2 = MustSetDomain.of(["l2", "l3"])
        self.assertEqual(mu1.join(mu2).items, frozenset({"l2"}))
        self.assertEqual(mu1.meet(mu2).items, frozenset({"l1", "l2", "l3"}))
        self.assertTrue(mu1.leq(mu1.join(mu2)))

    def test_functional_env_cow_and_smash_bottom(self) -> None:
        top_iv = Interval.top()
        e1 = FunctionalEnv.top_env(top_iv)
        self.assertTrue(e1.is_top())

        e2 = e1.set("x", Interval(0, 10))
        e3 = e1.set("x", Interval(5, 20)).set("y", Interval(1, 3))
        # Immutability check
        self.assertTrue(e1.is_top())
        self.assertFalse(e2.has_key("y"))

        joined = e2.join(e3)
        self.assertEqual(joined.get("x"), Interval(0, 20))
        self.assertEqual(joined.get("y"), Interval.top())

        met = e2.meet(e3)
        self.assertEqual(met.get("x"), Interval(5, 10))
        self.assertEqual(met.get("y"), Interval(1, 3))

        # Smash bottom
        bot_env = e2.set("z", Interval.bottom())
        self.assertTrue(bot_env.is_bottom())
        self.assertTrue(bot_env.leq(e2))
        self.assertEqual(bot_env.join(e2), e2)

        # Forget and restrict
        self.assertEqual(e3.forget("y").get("y"), Interval.top())
        self.assertEqual(e3.restrict(["x"]).get("y"), Interval.top())

    def test_reduced_product_and_trace_partition(self) -> None:
        def parity_reducer(comps):
            iv, cg = comps
            si = StridedInterval(iv, cg)
            return (si.interval, si.congruence)

        rp = ReducedProductDomain(
            (Interval(1, 9), CongruenceDomain.mod(2, 0)),
            reducers=(parity_reducer,),
        )
        self.assertEqual(rp.component(0), Interval(2, 8))
        # Empty reduction collapses to bottom
        rp_bot = ReducedProductDomain(
            (Interval.const(3), CongruenceDomain.mod(2, 0)),
            reducers=(parity_reducer,),
        )
        self.assertTrue(rp_bot.is_bottom())

        # Trace partitioning coalesces cleanly at max_partitions
        tp = TracePartitionDomain.single(
            Interval.const(0), key=("root",), max_partitions=2, seed_bottom=Interval.bottom()
        )
        p1 = TracePartitionDomain(
            {("a", "1"): Interval.const(1), ("a", "2"): Interval.const(3), ("b", "1"): Interval.const(10)},
            max_partitions=2,
            seed_bottom=Interval.bottom(),
        )
        self.assertEqual(len(p1), 2)
        self.assertEqual(p1.collapse(), Interval(1, 10))
        self.assertFalse(tp.is_bottom())


class TestIntervalDomain(unittest.TestCase):
    def test_exact_arithmetic_and_c_div_rem(self) -> None:
        a = Interval(-7, 5)
        b = Interval(2, 4)
        self.assertEqual(a.add(b), Interval(-5, 9))
        self.assertEqual(a.sub(b), Interval(-11, 3))
        self.assertEqual(a.mul(b), Interval(-28, 20))

        # C99 trunc-toward-zero division
        self.assertEqual(Interval.const(-7).sdiv(Interval.const(2)), Interval.const(-3))
        self.assertEqual(Interval.const(-7).srem(Interval.const(2)), Interval.const(-1))
        # Divisor crossing zero excludes 0 soundly
        d = Interval(-2, 3)
        self.assertEqual(Interval.const(10).div_zero_status(d), TernaryTruth.MAYBE)
        self.assertEqual(Interval.const(10).sdiv(d), Interval(-10, 10))
        self.assertEqual(Interval.const(10).div_zero_status(Interval.const(0)), TernaryTruth.DEFINITELY_TRUE)
        self.assertTrue(Interval.const(10).sdiv(Interval.const(0)).is_bottom())

    def test_bitwise_exactness_against_concrete_enumeration(self) -> None:
        ranges = [
            (Interval(0, 7), Interval(0, 7)),
            (Interval(3, 12), Interval(5, 9)),
            (Interval(-4, 5), Interval(1, 6)),
            (Interval(10, 10), Interval(0, 15)),
        ]
        for x_iv, y_iv in ranges:
            xs = list(range(int(x_iv.lo), int(x_iv.hi) + 1))
            ys = list(range(int(y_iv.lo), int(y_iv.hi) + 1))
            for op_name, fn, conc_fn in (
                ("and", lambda a, b: a.band(b, 8), lambda u, v: ((u & v) - 256 if (u & v) >= 128 else (u & v))),
                ("or", lambda a, b: a.bor(b, 8), lambda u, v: ((u | v) - 256 if (u | v) >= 128 else (u | v))),
                ("xor", lambda a, b: a.bxor(b, 8), lambda u, v: ((u ^ v) - 256 if (u ^ v) >= 128 else (u ^ v))),
            ):
                abs_iv = fn(x_iv, y_iv)
                for cx in xs:
                    for cy in ys:
                        ux = cx & 0xFF
                        uy = cy & 0xFF
                        res = conc_fn(ux, uy)
                        self.assertTrue(
                            abs_iv.contains(res),
                            f"Unsound {op_name} on {x_iv}, {y_iv}: concrete {cx} {op_name} {cy} = {res} not in {abs_iv}",
                        )

        # Unbounded & positive mask
        self.assertEqual(Interval.top().band(Interval.const(0xFF)), Interval(0, 255))

    def test_overflow_refinement_and_widening(self) -> None:
        i32 = IntType(32, True, "int")
        self.assertEqual(Interval(0, 100).check_overflow(i32), OverflowStatus.NO_OVERFLOW)
        self.assertEqual(Interval(2147483640, 2147483650).check_overflow(i32), OverflowStatus.MAY_OVERFLOW)
        self.assertEqual(Interval(2147483648, 2147483700).check_overflow(i32), OverflowStatus.MUST_OVERFLOW)

        # Backward refinement on comparisons & logical ops
        x = Interval(0, 20)
        y = Interval(5, 15)
        xt, yt = Interval.refine_cmp(IROpcode.CMP_SLT, x, y, truth=True)
        self.assertEqual(xt, Interval(0, 14))
        self.assertEqual(yt, Interval(5, 15))
        xf, yf = Interval.refine_cmp(IROpcode.CMP_SLT, x, y, truth=False)
        self.assertEqual(xf, Interval(5, 20))
        self.assertEqual(yf, Interval(5, 15))

        # Threshold widening + narrowing
        w = Interval(0, 3).widen_with_thresholds(Interval(0, 4), (0, 10, 64))
        self.assertEqual(w, Interval(0, 10))
        self.assertEqual(Interval(0, POS_INF).narrow(Interval(0, 9)), Interval(0, 9))
        self.assertEqual(Interval(0, 64).narrow_bounded(Interval(0, 9)), Interval(0, 9))


class TestCongruenceAndStridedInterval(unittest.TestCase):
    def test_congruence_crt_meet_and_join(self) -> None:
        g, _, _ = extended_gcd(6, 10)
        self.assertEqual(g, 2)

        c1 = CongruenceDomain.mod(4, 1)  # 4k + 1
        c2 = CongruenceDomain.mod(6, 3)  # 6k + 3
        # x == 1 (mod 4) and x == 3 (mod 6) => x == 9 (mod 12)
        m = c1.meet(c2)
        self.assertEqual(m, CongruenceDomain.mod(12, 9))
        self.assertTrue(m.contains(9) and m.contains(21))

        # Incompatible congruences => bottom
        self.assertTrue(CongruenceDomain.mod(2, 0).meet(CongruenceDomain.mod(2, 1)).is_bottom())

        # Join of 4Z+1 and 4Z+3 => 2Z+1
        self.assertEqual(CongruenceDomain.mod(4, 1).join(CongruenceDomain.mod(4, 3)), CongruenceDomain.mod(2, 1))

    def test_strided_interval_reduction_and_alignment(self) -> None:
        si = StridedInterval(Interval(1, 15), CongruenceDomain.mod(4, 0))
        self.assertEqual(si.interval, Interval(4, 12))
        self.assertEqual(si.is_aligned(4), TernaryTruth.DEFINITELY_TRUE)
        self.assertEqual(si.is_aligned(8), TernaryTruth.MAYBE)

        # Single element surviving reduction
        si_single = StridedInterval(Interval(3, 6), CongruenceDomain.mod(4, 1))
        self.assertEqual(si_single.singleton_value(), 5)

        # Empty intersection collapses to Bottom
        self.assertTrue(StridedInterval(Interval(6, 7), CongruenceDomain.mod(4, 1)).is_bottom())

        # Congruence equality comparison pruning
        a = StridedInterval(Interval(0, 100), CongruenceDomain.mod(2, 0))
        b = StridedInterval(Interval(0, 100), CongruenceDomain.mod(2, 1))
        self.assertEqual(a.eval_cmp(IROpcode.CMP_EQ, b).singleton_value(), 0)
        self.assertEqual(a.eval_cmp(IROpcode.CMP_NE, b).singleton_value(), 1)


class TestOctagonDomain(unittest.TestCase):
    def test_tight_closure_and_infeasibility(self) -> None:
        # Z-tightness: x + y <= 3 and x - y <= 2 => 2x <= 5 => x <= 2
        o = OctagonDomain.top(["x", "y"])
        o = o.assume_oct_constraint(1, "x", 1, "y", 3)
        o = o.assume_oct_constraint(1, "x", -1, "y", 2)
        self.assertEqual(o.extract_interval("x"), Interval(NEG_INF, 2))

        # Contradiction in Z that is feasible in R: 2x <= 3 and -2x <= -3
        o_bad = OctagonDomain.top(["x", "y"])
        o_bad = o_bad.assume_oct_constraint(1, "x", 1, "y", 1)
        o_bad = o_bad.assume_oct_constraint(1, "x", -1, "y", 2)
        o_bad = o_bad.assume_oct_constraint(-1, "x", 0, None, -2)
        self.assertTrue(o_bad.is_bottom())

    def test_invertible_assignments_and_forget(self) -> None:
        o = OctagonDomain.top()
        o = o.assign_const("i", 0).assume_interval("n", Interval(1, 10))
        o = o.assume_cmp_vars(IROpcode.CMP_SLT, "i", "n", truth=True)
        # i == 0 and n in [1, 10] => i - n in [-10, -1]
        self.assertEqual(o.extract_diff_interval("i", "n"), Interval(-10, -1))
        # Invertible update i = i + 1 preserves i - n <= 0
        o2 = o.assign_var_plus_const("i", "i", 1)
        self.assertEqual(o2.extract_interval("i"), Interval(1, 1))
        self.assertEqual(o2.extract_diff_interval("i", "n"), Interval(-9, 0))

        # Non-singleton interval update i in [0, 9] -> [1, 10]
        o_rng = (
            OctagonDomain.top()
            .assume_interval("i", Interval(0, 9))
            .assume_interval("n", Interval(1, 10))
            .assume_cmp_vars(IROpcode.CMP_SLT, "i", "n", truth=True)
        )
        o_rng2 = o_rng.assign_var_plus_const("i", "i", 1)
        self.assertEqual(o_rng2.extract_interval("i"), Interval(1, 10))
        self.assertEqual(o_rng2.extract_diff_interval("i", "n"), Interval(-9, 0))

        # Negation self-update x = -x + 10
        o3 = OctagonDomain.top().assume_interval("x", Interval(1, 4))
        o4 = o3.assign_neg_var_plus_const("x", "x", 10)
        self.assertEqual(o4.extract_interval("x"), Interval(6, 9))

        # Forget preserves transitive relation between x and z
        ot = OctagonDomain.top()
        ot = ot.assume_cmp_vars(IROpcode.CMP_SLE, "x", "y")
        ot = ot.assume_cmp_vars(IROpcode.CMP_SLE, "y", "z")
        ot_f = ot.forget("y")
        self.assertEqual(ot_f.extract_diff_interval("x", "z"), Interval(NEG_INF, 0))

    def test_neq_tightening_and_widening_convergence(self) -> None:
        o = OctagonDomain.top().assume_cmp_vars(IROpcode.CMP_SLE, "i", "n")
        o_lt = o.assume_cmp_vars(IROpcode.CMP_NE, "i", "n", truth=True)
        self.assertEqual(o_lt.extract_diff_interval("i", "n"), Interval(NEG_INF, -1))

        # Widening loop convergence test (with threshold 0 preserving i - n <= 0)
        state = OctagonDomain.top().assign_const("i", 0).assign_const("n", 10)
        for _ in range(30):
            body = state.assume_cmp_vars(IROpcode.CMP_SLT, "i", "n")
            nxt_body = body.assign_var_plus_const("i", "i", 1)
            joined = state.join(nxt_body)
            widened = state.widen_with_thresholds(joined, (-1, 0, 1, 10))
            if widened.leq(state):
                state = widened
                break
            state = widened
        self.assertTrue(state.extract_interval("i").lo == 0)
        self.assertLessEqual(state.extract_diff_interval("i", "n").hi, 0)


class TestBitmaskAndSignDomain(unittest.TestCase):
    def test_bitmask_add_sub_soundness_exhaustive_4bit(self) -> None:
        # Verify KnownBits addition and subtraction over 4-bit patterns
        samples = [
            BitmaskDomain.const(3, 4),
            BitmaskDomain(0b0100, 0b0010, 4),  # ?01? = {2, 3, 10, 11}
            BitmaskDomain(0b0001, 0b0000, 4),  # ???0 (even)
            BitmaskDomain(0b1000, 0b0001, 4),  # 0??1 (odd < 8)
        ]

        def concretize(bm: BitmaskDomain):
            return [
                v for v in range(16)
                if ((v & bm.ones) == bm.ones) and (((~v) & bm.zeros) == bm.zeros)
            ]

        for a in samples:
            for b in samples:
                sum_bm = a.add(b)
                sub_bm = a.sub(b)
                ca = concretize(a)
                cb = concretize(b)
                for va in ca:
                    for vb in cb:
                        s = (va + vb) & 0xF
                        d = (va - vb) & 0xF
                        self.assertEqual(s & sum_bm.ones, sum_bm.ones)
                        self.assertEqual((~s) & sum_bm.zeros, sum_bm.zeros)
                        self.assertEqual(d & sub_bm.ones, sub_bm.ones)
                        self.assertEqual((~d) & sub_bm.zeros, sub_bm.zeros)

    def test_bitmask_sign_interval_reduction(self) -> None:
        bsi = BitmaskSignInterval(
            BitmaskDomain.top(8),
            SignDomain.non_zero(),
            Interval(0, 7),
            signed=True,
        )
        self.assertEqual(bsi.interval, Interval(1, 7))
        self.assertTrue(bsi.bitmask.sign_bit_is_zero())
        self.assertEqual(bsi.sign, SignDomain.pos())

        # Bitmask forces interval tightening
        even_low = BitmaskSignInterval(
            BitmaskDomain(0b11110000, 0b00000001, 8),
            SignDomain.top(),
            Interval.top(),
            signed=True,
        )
        self.assertEqual(even_low.interval, Interval(1, 15))
        self.assertEqual(even_low.sign, SignDomain.pos())


class TestHeapAndConcurrencyDomains(unittest.TestCase):
    def test_heap_ownership_uaf_double_free_and_bounds(self) -> None:
        h = HeapDomain.top()
        h, hz = h.allocate(
            "heap:test#1",
            "p",
            kind=MemoryRegionKind.HEAP_ALLOC,
            function_name="test",
            size_bytes=Interval.const(16),
            init_state=InitState.UNINIT,
            may_fail_null=False,
        )
        self.assertEqual(hz, [])
        ptr = h.get_ptr("p")
        self.assertEqual(ptr.nullability, Nullability.NOT_NULL)

        # In-bounds write marks initialized
        h, hz_w = h.store_cell(ptr, AbstractMemValue(StridedInterval.const(42), AbstractPtr.top()))
        self.assertEqual(hz_w, [])
        _, hz_r = h.check_access(ptr, 4, is_write=False)
        self.assertEqual(hz_r, [])

        # Out-of-bounds access at offset 16 (accessing 4 bytes)
        oob_ptr = ptr.with_offset_delta(Interval.const(16))
        _, hz_oob = h.check_access(oob_ptr, 4, is_write=True)
        self.assertTrue(any(x.category == BugCategory.BUFFER_OVERFLOW for x in hz_oob))

        # Underflow access at offset -4
        neg_ptr = ptr.with_offset_delta(Interval.const(-4))
        _, hz_und = h.check_access(neg_ptr, 4, is_write=False)
        self.assertTrue(any(x.category == BugCategory.BUFFER_UNDERFLOW for x in hz_und))

        # Free & UAF & Double Free
        h_freed, hz_f1 = h.free_ptr(ptr)
        self.assertEqual(hz_f1, [])
        _, hz_uaf = h_freed.check_access(ptr, 4, is_write=False)
        self.assertTrue(any(x.category == BugCategory.USE_AFTER_FREE for x in hz_uaf))
        _, hz_df = h_freed.free_ptr(ptr)
        self.assertTrue(any(x.category == BugCategory.DOUBLE_FREE for x in hz_df))

        # Conditional free join preserves May-Owned & May-Freed -> Potential Leak at exit
        h_join = h.join(h_freed)
        _, exit_hz = h_join.check_function_exit("test", None, report_potential_leaks=True)
        self.assertTrue(any(x.category == BugCategory.POTENTIAL_MEMORY_LEAK for x in exit_hz))

    def test_concurrency_lockset_and_threads(self) -> None:
        c1 = ConcurrencyDomain.top()
        ls1 = c1.lockset.acquire(["mu1"], LockMode.EXCLUSIVE, LockKind.MUTEX).acquire(
            ["mu2"], LockMode.EXCLUSIVE, LockKind.MUTEX
        )
        ls2 = c1.lockset.acquire(["mu1"], LockMode.EXCLUSIVE, LockKind.MUTEX)
        joined = ls1.join(ls2)
        self.assertTrue(joined.must_hold("mu1"))
        self.assertFalse(joined.must_hold("mu2"))
        self.assertTrue(joined.may_hold("mu2"))
        # Ambiguous lock target only updates may_held
        ls_ambig = c1.lockset.acquire(["mu1", "mu2"], LockMode.EXCLUSIVE, LockKind.MUTEX)
        self.assertFalse(ls_ambig.must_hold("mu1"))
        self.assertTrue(ls_ambig.may_hold("mu1"))

        ls_rel, missing = joined.release(["mu3"])
        self.assertTrue(missing)
        ls_ok, missing2 = ls2.release(["mu1"])
        self.assertFalse(missing2)
        self.assertFalse(ls_ok.may_hold("mu1"))

        # Thread lifecycle & atomic publication
        cc = c1.spawn_thread("th1", "worker", ["heap:1"]).join_thread(["th1"])
        self.assertEqual(cc.threads["th1"].lifecycle, ThreadLifecycle.JOINED)
        self.assertEqual(cc.get_escape("heap:1"), EscapeState.THREAD_ESCAPED)
        cc2 = cc.publish_atomic("flag", MemoryOrder.RELEASE)
        self.assertEqual(cc2.atomics["flag"], AtomicPubState.RELEASE_ACQUIRE)


if __name__ == "__main__":
    unittest.main()
