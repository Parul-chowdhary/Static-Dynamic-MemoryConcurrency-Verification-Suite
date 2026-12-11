"""Coverage-Guided Input & Concurrency Schedule Fuzzer for MemConVerify.

Combines AFL/LibFuzzer-style coverage guidance with PCT schedule fuzzing:
- Extracts integer literals and branch/switch comparison constants from the IRModule
  into a mutation dictionary to crack magic-value and bounds-guarded branches
- Tracks basic-block coverage, CFG edge coverage, and log2 edge hit-count buckets
  (so loop iteration counts trigger new coverage buckets)
- Jointly mutates `__VERIFIER_nondet_*` input vectors and thread schedule seeds
  (PCTScheduler with calibrated concurrent step bounds and RandomYieldScheduler)
- Preserves and minimizes interesting seeds discovering new coverage or unique bugs
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

from ..core.config import DynamicConfig
from ..core.diagnostics import DiagnosticCollection
from ..core.telemetry import BudgetTracker
from ..core.types import DataLayout
from ..frontend.ir import IRConst, IRModule, IROpcode
from .heap_tracker import HeapSummary
from .vm import (
    IRVirtualMachine,
    PCTScheduler,
    RandomYieldScheduler,
    RoundRobinScheduler,
    ThreadScheduler,
    VMRunResult,
)


@dataclass
class FuzzSeed:
    """Single corpus entry pairing an input tape with a concurrency schedule seed."""

    inputs: List[int]
    schedule_policy: str = "pct"
    schedule_seed: int = 0
    pct_depth: int = 3
    covered_blocks: int = 0
    covered_edges: int = 0
    energy: float = 1.0
    generation: int = 0
    exec_steps: int = 0


@dataclass
class FuzzResult:
    """Aggregated outcome across all coverage-guided fuzzing iterations."""

    diagnostics: DiagnosticCollection = field(default_factory=DiagnosticCollection)
    runs_executed: int = 0
    total_steps: int = 0
    covered_blocks: Set[Tuple[str, str]] = field(default_factory=set)
    covered_edges: Set[Tuple[str, str, str]] = field(default_factory=set)
    corpus_size: int = 0
    best_heap_summary: HeapSummary = field(default_factory=HeapSummary)
    interesting_inputs: List[List[int]] = field(default_factory=list)
    observed_concurrent_steps: int = 0


class IRConstantDictionary:
    """Extracts branch, switch, and allocation constants from an IRModule for smart fuzzing."""

    _CMP_OPCODES = frozenset(
        {
            IROpcode.CMP_EQ,
            IROpcode.CMP_NE,
            IROpcode.CMP_SLT,
            IROpcode.CMP_SLE,
            IROpcode.CMP_SGT,
            IROpcode.CMP_SGE,
            IROpcode.CMP_ULT,
            IROpcode.CMP_ULE,
            IROpcode.CMP_UGT,
            IROpcode.CMP_UGE,
        }
    )

    _BASE_BOUNDARY_VALUES: Tuple[int, ...] = (
        0,
        1,
        -1,
        2,
        -2,
        3,
        4,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        127,
        128,
        255,
        256,
        1024,
        -128,
        -256,
        0x7FFFFFFF,
        -0x80000000,
    )

    @classmethod
    def extract_tiered(cls, module: IRModule) -> Tuple[List[int], List[int]]:
        """Return (branch_constants, full_dictionary) prioritizing comparison & switch literals."""
        seen: Set[int] = set()
        branch_consts: List[int] = []
        ordered: List[int] = []

        def add_val(v: int, bucket: Optional[List[int]] = None) -> None:
            if -0x100000000 <= v <= 0x100000000 and v not in seen:
                seen.add(v)
                ordered.append(v)
                if bucket is not None:
                    bucket.append(v)

        raw_branch: List[int] = []
        raw_other: List[int] = []

        for fn in module.defined_functions():
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.SWITCH:
                    for case_v, _ in ins.switch_cases:
                        raw_branch.append(case_v)
                elif ins.opcode in cls._CMP_OPCODES:
                    for op in ins.operands:
                        if (
                            isinstance(op, IRConst)
                            and not op.is_null
                            and isinstance(op.value, int)
                            and not isinstance(op.value, bool)
                        ):
                            raw_branch.append(int(op.value))
                else:
                    for op in ins.operands:
                        if (
                            isinstance(op, IRConst)
                            and not op.is_null
                            and isinstance(op.value, int)
                            and not isinstance(op.value, bool)
                        ):
                            raw_other.append(int(op.value))

        # Tier 1: exact branch/switch constants first
        for c in raw_branch:
            add_val(c, branch_consts)
        # Tier 2: off-by-one neighbors of branch/switch constants
        for c in raw_branch:
            add_val(c - 1)
            add_val(c + 1)
            if c != 0:
                add_val(-c)
        # Tier 3: non-branch literals + boundary values
        for c in raw_other:
            add_val(c)
        for b in cls._BASE_BOUNDARY_VALUES:
            add_val(b)

        return branch_consts, ordered

    @classmethod
    def extract(cls, module: IRModule) -> List[int]:
        _, full = cls.extract_tiered(module)
        return full


class InputMutator:
    """Deterministic mutation operators over integer `__VERIFIER_nondet_*` vectors."""

    @staticmethod
    def mutate(
        base_inputs: Sequence[int],
        rng: random.Random,
        dictionary: Sequence[int],
        branch_consts: Sequence[int] = (),
        partner_inputs: Optional[Sequence[int]] = None,
        min_len: int = 1,
        max_len: int = 64,
    ) -> List[int]:
        out = list(base_inputs) if base_inputs else [0]
        # Prefer single-element mutations to preserve discovered branch prefixes
        num_mutations = rng.choice((1, 1, 1, 2))

        for _ in range(num_mutations):
            if not out:
                out.append(rng.choice(dictionary) if dictionary else 0)
            op = rng.randint(0, 9)
            idx = rng.randrange(len(out))

            if op in (0, 1, 2) and (branch_consts or dictionary):
                # Inject comparison/switch constant or general dictionary value
                if branch_consts and (not dictionary or rng.random() < 0.75):
                    out[idx] = rng.choice(branch_consts)
                else:
                    out[idx] = rng.choice(dictionary)
            elif op == 3:
                # Small arithmetic tweak
                delta = rng.choice((-16, -8, -4, -2, -1, 1, 2, 4, 8, 16))
                out[idx] = out[idx] + delta
            elif op == 4:
                # Single-bit flip within 32-bit range
                bit = rng.randint(0, 30)
                out[idx] = out[idx] ^ (1 << bit)
            elif op == 5:
                # Sign flip
                out[idx] = -out[idx]
            elif op == 6:
                # Uniform small/medium integer replacement
                out[idx] = rng.randint(-64, 256)
            elif op == 7 and partner_inputs:
                # Crossover splice with another corpus seed
                p_list = list(partner_inputs)
                if p_list:
                    cut = rng.randint(0, min(len(out), len(p_list)))
                    out = out[:cut] + p_list[cut:]
                    if len(out) > max_len:
                        out = out[:max_len]
            elif op == 8 and len(out) < max_len:
                # Extend input vector
                pool = branch_consts if (branch_consts and rng.random() < 0.7) else dictionary
                extra = rng.choice(pool) if pool else rng.randint(-16, 64)
                out.append(extra)
            elif op == 9 and len(out) > min_len:
                # Shrink input vector
                out.pop(idx)

        return out[:max_len]


class CoverageConcurrencyFuzzer:
    """Coverage-guided input & concurrency-schedule fuzzer over IRModules."""

    def __init__(
        self,
        config: Optional[DynamicConfig] = None,
        layout: Optional[DataLayout] = None,
        check_signed_overflow: bool = False,
    ) -> None:
        self.config = config or DynamicConfig()
        self.layout = layout or DataLayout()
        self.check_signed_overflow = check_signed_overflow

    @staticmethod
    def _hit_bucket(count: int) -> int:
        if count <= 1:
            return 1
        if count == 2:
            return 2
        if count == 3:
            return 3
        if count <= 7:
            return 4
        if count <= 15:
            return 5
        if count <= 31:
            return 6
        if count <= 127:
            return 7
        return 8

    @staticmethod
    def _has_nondet(module: IRModule) -> bool:
        for fn in module.defined_functions():
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.NONDET:
                    return True
        return False

    @staticmethod
    def _has_concurrency(module: IRModule) -> bool:
        for fn in module.defined_functions():
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.THREAD_SPAWN:
                    return True
        return False

    def fuzz(
        self,
        module: IRModule,
        entry: str = "main",
        initial_runs: Sequence[VMRunResult] = (),
        budget: Optional[BudgetTracker] = None,
        max_iterations: Optional[int] = None,
    ) -> FuzzResult:
        rng = random.Random(self.config.fuzz_seed)
        branch_consts, dictionary = IRConstantDictionary.extract_tiered(module)
        has_nondet = self._has_nondet(module)
        has_threads = self._has_concurrency(module)
        iterations = max_iterations if max_iterations is not None else self.config.fuzz_iterations

        result = FuzzResult()
        seen_edge_buckets: Set[Tuple[str, str, str, int]] = set()
        seen_bug_keys: Set[Tuple[str, str, str, int]] = set()
        corpus: List[FuzzSeed] = []
        # AFL-style deterministic single-slot sweep queue for newly discovered seeds
        det_queue: Deque[Tuple[List[int], str, int, int, int]] = deque()
        queued_tapes: Set[Tuple[int, ...]] = set()
        max_conc_steps = 32

        def enqueue_det_sweeps(seed_inputs: List[int], policy: str, sched_seed: int, pct_depth: int, gen: int) -> None:
            if not has_nondet or not branch_consts or not seed_inputs:
                return
            max_slots = min(len(seed_inputs), 6)
            sweep_vals = branch_consts[:8]
            for s_idx in range(max_slots):
                for c_val in sweep_vals:
                    if seed_inputs[s_idx] == c_val:
                        continue
                    cand = list(seed_inputs)
                    cand[s_idx] = c_val
                    key = tuple(cand)
                    if key not in queued_tapes:
                        queued_tapes.add(key)
                        det_queue.append((cand, policy, sched_seed, pct_depth, gen))

        def absorb_run(
            run_res: VMRunResult,
            policy: str,
            sched_seed: int,
            pct_depth: int,
            generation: int,
        ) -> bool:
            nonlocal max_conc_steps
            result.runs_executed += 1
            result.total_steps += run_res.steps_executed
            if run_res.concurrent_steps > max_conc_steps:
                max_conc_steps = run_res.concurrent_steps
            result.observed_concurrent_steps = max(result.observed_concurrent_steps, run_res.concurrent_steps)

            new_cov = False
            for blk in run_res.covered_blocks:
                if blk not in result.covered_blocks:
                    result.covered_blocks.add(blk)
                    new_cov = True

            for edge, cnt in run_res.edge_hit_counts.items():
                if edge not in result.covered_edges:
                    result.covered_edges.add(edge)
                    new_cov = True
                eb = (*edge, self._hit_bucket(cnt))
                if eb not in seen_edge_buckets:
                    seen_edge_buckets.add(eb)
                    new_cov = True

            new_bug = False
            for diag in run_res.diagnostics:
                key = diag.dedup_key
                if key not in seen_bug_keys:
                    seen_bug_keys.add(key)
                    new_bug = True
                result.diagnostics.add(diag)

            if run_res.heap_summary.total_leaked_bytes >= result.best_heap_summary.total_leaked_bytes:
                result.best_heap_summary = run_res.heap_summary

            if (new_cov or new_bug or not corpus) and not run_res.aborted_by_assume:
                trimmed = list(run_res.inputs_consumed)
                seed_entry = FuzzSeed(
                    inputs=trimmed,
                    schedule_policy=policy,
                    schedule_seed=sched_seed,
                    pct_depth=pct_depth,
                    covered_blocks=len(run_res.covered_blocks),
                    covered_edges=len(run_res.covered_edges),
                    energy=(3.0 if new_bug else (2.0 if new_cov else 1.0)),
                    generation=generation,
                    exec_steps=run_res.steps_executed,
                )
                corpus.append(seed_entry)
                if trimmed:
                    queued_tapes.add(tuple(trimmed))
                    if trimmed not in result.interesting_inputs:
                        result.interesting_inputs.append(trimmed)
                if new_cov:
                    enqueue_det_sweeps(trimmed, policy, sched_seed, pct_depth, generation + 1)
            return new_cov or new_bug

        # Absorb any pilot runs already executed
        for idx, prev_run in enumerate(initial_runs):
            absorb_run(prev_run, "round_robin", idx, self.config.pct_depth_bound, 0)

        vm = IRVirtualMachine(
            config=self.config,
            layout=self.layout,
            check_signed_overflow=self.check_signed_overflow,
        )

        # Deterministic initial seed probes (branch constants first)
        if not corpus:
            probe_inputs: List[int] = [0] * 8
            probe_run = vm.run(module, entry=entry, scheduler=RoundRobinScheduler(), inputs=probe_inputs)
            absorb_run(probe_run, "round_robin", 0, self.config.pct_depth_bound, 0)

        if has_nondet:
            probe_pool = branch_consts or dictionary
            dict_probes = [c for c in probe_pool[: min(12, max(1, iterations // 2))]]
            for idx, const_val in enumerate(dict_probes):
                if budget is not None and budget.is_exceeded():
                    break
                if result.runs_executed >= iterations + len(initial_runs):
                    break
                tape = [const_val] * max(1, min(8, len(corpus[0].inputs) + 2))
                sched = self._make_scheduler("pct", idx, self.config.pct_depth_bound, max_conc_steps)
                run_res = vm.run(module, entry=entry, scheduler=sched, inputs=tape, fallback_seed=idx)
                absorb_run(run_res, "pct", idx, self.config.pct_depth_bound, 1)

        # Main coverage-guided fuzzing loop (Stage 1: deterministic sweeps, Stage 2: havoc/PCT mutations)
        for it in range(iterations):
            if budget is not None and budget.is_exceeded():
                break
            if result.runs_executed >= iterations + len(initial_runs):
                break

            if det_queue:
                mutated_inputs, policy, sched_seed, pct_depth, gen = det_queue.popleft()
                parent = corpus[0]
            else:
                parent = self._select_seed(corpus, rng)
                partner = rng.choice(corpus) if len(corpus) > 1 else None
                gen = parent.generation + 1

                if has_nondet:
                    if has_threads and rng.random() < 0.35:
                        mutated_inputs = list(parent.inputs)
                    else:
                        target_len = max(1, len(parent.inputs) or 4)
                        mutated_inputs = InputMutator.mutate(
                            parent.inputs,
                            rng=rng,
                            dictionary=dictionary,
                            branch_consts=branch_consts,
                            partner_inputs=partner.inputs if partner else None,
                            min_len=1,
                            max_len=max(16, target_len + 8),
                        )
                else:
                    mutated_inputs = []

                if has_threads:
                    policy = "pct" if rng.random() < 0.8 else "random"
                    sched_seed = rng.randint(0, 1_000_000)
                    pct_depth = rng.choice((2, self.config.pct_depth_bound, self.config.pct_depth_bound + 1))
                else:
                    policy = "round_robin"
                    sched_seed = it
                    pct_depth = self.config.pct_depth_bound

            sched = self._make_scheduler(policy, sched_seed, pct_depth, max_conc_steps)
            run_res = vm.run(
                module,
                entry=entry,
                scheduler=sched,
                inputs=mutated_inputs,
                fallback_seed=self.config.fuzz_seed + it,
            )
            gained = absorb_run(run_res, policy, sched_seed, pct_depth, gen)
            if gained:
                parent.energy = min(8.0, parent.energy + 0.5)
            else:
                parent.energy = max(0.25, parent.energy * 0.92)

        result.corpus_size = len(corpus)
        return result

    def _make_scheduler(
        self, policy: str, seed: int, pct_depth: int, est_steps: int
    ) -> ThreadScheduler:
        if policy == "pct":
            return PCTScheduler(
                seed=seed,
                max_threads=self.config.max_threads,
                depth_bound=pct_depth,
                estimated_steps=max(16, int(est_steps * 1.25)),
            )
        if policy == "random":
            return RandomYieldScheduler(seed=seed)
        return RoundRobinScheduler()

    @staticmethod
    def _select_seed(corpus: List[FuzzSeed], rng: random.Random) -> FuzzSeed:
        if len(corpus) == 1:
            return corpus[0]
        weights = [max(0.1, s.energy * (1.0 + 0.1 * s.covered_edges)) for s in corpus]
        return rng.choices(corpus, weights=weights, k=1)[0]
