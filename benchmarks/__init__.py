"""Benchmark manifest and loader for MemConVerify systems programs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Set

from memcon_verify.core.diagnostics import BugCategory


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    filename: str
    description: str
    expected_categories: Set[BugCategory]
    expect_clean: bool = False

    def load_source(self) -> str:
        path = Path(__file__).resolve().parent / self.filename
        return path.read_text(encoding="utf-8")


BENCHMARKS: List[BenchmarkSpec] = [
    BenchmarkSpec(
        name="slab_allocator_buggy",
        filename="slab_allocator_buggy.sc",
        description="Kernel slab allocator with early-return leak, double-free, and use-after-free",
        expected_categories={
            BugCategory.MEMORY_LEAK,
            BugCategory.DOUBLE_FREE,
            BugCategory.USE_AFTER_FREE,
        },
    ),
    BenchmarkSpec(
        name="slab_allocator_clean",
        filename="slab_allocator_clean.sc",
        description="Properly validated slab allocator with null checks and clean teardown",
        expected_categories=set(),
        expect_clean=True,
    ),
    BenchmarkSpec(
        name="lru_cache_deadlock",
        filename="lru_cache_deadlock.sc",
        description="Concurrent LRU cache exhibiting ABBA lock-order inversion deadlock",
        expected_categories={BugCategory.DEADLOCK_CYCLE},
    ),
    BenchmarkSpec(
        name="lru_cache_gatelock_clean",
        filename="lru_cache_gatelock_clean.sc",
        description="Concurrent LRU cache guarded by outer gate lock (false-positive test)",
        expected_categories=set(),
        expect_clean=True,
    ),
    BenchmarkSpec(
        name="ring_buffer_race",
        filename="ring_buffer_race.sc",
        description="Producer-consumer ring buffer with data race and unheld mutex on cond_signal",
        expected_categories={BugCategory.DATA_RACE, BugCategory.CONDVAR_MISUSE},
    ),
    BenchmarkSpec(
        name="ring_buffer_clean",
        filename="ring_buffer_clean.sc",
        description="Properly mutex-synchronized ring buffer",
        expected_categories=set(),
        expect_clean=True,
    ),
    BenchmarkSpec(
        name="rwlock_tx_upgrade",
        filename="rwlock_tx_upgrade.sc",
        description="Database transaction with RWLock upgrade deadlock and early-return lock leak",
        expected_categories={BugCategory.RWLOCK_UPGRADE_DEADLOCK, BugCategory.LOCK_LEAK},
    ),
    BenchmarkSpec(
        name="packet_router_overflow",
        filename="packet_router_overflow.sc",
        description="Packet router with symbolic branch-guarded memory leak and buffer overflow",
        expected_categories={BugCategory.MEMORY_LEAK, BugCategory.BUFFER_OVERFLOW},
    ),
    BenchmarkSpec(
        name="dining_philosophers_3cycle",
        filename="dining_philosophers_3cycle.sc",
        description="Three-thread cyclic lock dependency (L1 -> L2 -> L3 -> L1)",
        expected_categories={BugCategory.DEADLOCK_CYCLE},
    ),
]
