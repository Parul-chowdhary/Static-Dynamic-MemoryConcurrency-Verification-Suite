"""ShadowHeap: Byte-Addressable Segmented Memory Safety & Valgrind-Style Leak Classifier.

Implements dynamic memory safety instrumentation for the MemConVerify IR Virtual Machine:
- Segmented virtual address space separating Function, Global/String, Heap, and Stack blocks
- Redzone padding before and after every allocation to catch spatial underflows/overflows
- Pointer provenance fallback to detect large-stride out-of-bounds accesses beyond redzones
- Byte-granular initialization shadow memory detecting uninitialized reads (while preserving
  per-byte initialization across memcpy/memmove)
- FIFO quarantine buffer of freed heap blocks and retired stack frames for temporal detection
  of use-after-free, double-free, invalid-free, and dangling stack pointer accesses
- End-of-execution mark-sweep reachability leak classifier partitioning unfreed heap blocks into:
  * Definitely Lost (MEMORY_LEAK)
  * Indirectly Lost (MEMORY_LEAK)
  * Possibly Lost via interior pointers (POTENTIAL_MEMORY_LEAK)
  * Still Reachable from globals/active roots
"""

from __future__ import annotations

import struct
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Counterexample,
    Diagnostic,
    EngineSource,
    WitnessStep,
)
from ..core.source import SourceSpan


class BlockKind(str, Enum):
    """Virtual address segment classification for allocated memory blocks."""

    FUNCTION = "function"
    GLOBAL = "global"
    STRING = "string"
    HEAP = "heap"
    STACK = "stack"


class BlockState(str, Enum):
    """Temporal lifecycle state of a ShadowHeap memory block."""

    LIVE = "live"
    FREED_HEAP = "freed_heap"
    FREED_STACK = "freed_stack"


class LeakClassification(str, Enum):
    """Valgrind Memcheck-style reachability classification for unfreed heap blocks."""

    DEFINITELY_LOST = "definitely_lost"
    INDIRECTLY_LOST = "indirectly_lost"
    POSSIBLY_LOST = "possibly_lost"
    STILL_REACHABLE = "still_reachable"


@dataclass(frozen=True)
class CallFrameInfo:
    """Captured stack frame summary preserved on heap allocation call stacks."""

    func_name: str
    span: Optional[SourceSpan] = None

    def format_short(self) -> str:
        if self.span is not None:
            return f"{self.func_name} ({self.span.format_short()})"
        return self.func_name


@dataclass
class MemoryBlock:
    """Single contiguous allocated memory region with redzones and byte-level shadow bits."""

    block_id: int
    kind: BlockKind
    state: BlockState
    base_addr: int
    size: int
    redzone_bytes: int
    data: bytearray
    init_shadow: bytearray
    alloc_thread: str = "main"
    alloc_func: str = "<global>"
    alloc_span: Optional[SourceSpan] = None
    alloc_call_stack: Tuple[CallFrameInfo, ...] = ()
    name: str = ""
    is_const: bool = False
    free_thread: Optional[str] = None
    free_func: Optional[str] = None
    free_span: Optional[SourceSpan] = None
    pointer_offsets: Set[int] = field(default_factory=set)

    @property
    def seg_start(self) -> int:
        return self.base_addr - self.redzone_bytes

    @property
    def seg_end(self) -> int:
        return self.base_addr + self.size + self.redzone_bytes

    @property
    def payload_end(self) -> int:
        return self.base_addr + self.size

    def contains_payload(self, addr: int) -> bool:
        return self.base_addr <= addr < self.payload_end

    def contains_segment(self, addr: int) -> bool:
        return self.seg_start <= addr < self.seg_end

    def is_interior_pointer(self, addr: int) -> bool:
        return self.base_addr < addr < self.payload_end

    def is_freed(self) -> bool:
        return self.state != BlockState.LIVE

    def release_payload_storage(self) -> None:
        """Drop byte buffers when evicted from quarantine while keeping bounds metadata."""
        self.data = bytearray()
        self.init_shadow = bytearray()
        self.pointer_offsets.clear()


@dataclass
class MemoryViolation:
    """Structured memory safety defect discovered by ShadowHeap during execution."""

    category: BugCategory
    severity: BugSeverity
    message: str
    addr: int
    access_size: int = 0
    block: Optional[MemoryBlock] = None
    thread_name: str = "main"
    function_name: str = "<global>"
    span: Optional[SourceSpan] = None
    secondary_spans: List[Tuple[str, SourceSpan]] = field(default_factory=list)
    remediation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_diagnostic(
        self,
        witness: Optional[List[WitnessStep]] = None,
        counterexample: Optional[Counterexample] = None,
    ) -> Diagnostic:
        return Diagnostic(
            category=self.category,
            severity=self.severity,
            confidence=Confidence.CONFIRMED,
            engine=EngineSource.DYNAMIC_VM,
            message=self.message,
            function_name=self.function_name,
            span=self.span,
            secondary_spans=list(self.secondary_spans),
            witness=list(witness or ()),
            counterexample=counterexample,
            remediation=self.remediation,
            metadata=dict(self.metadata),
        )


@dataclass
class LeakRecord:
    """Detailed reachability and call-stack record for an unfreed heap allocation."""

    classification: LeakClassification
    block_id: int
    size_bytes: int
    base_addr: int
    alloc_thread: str
    alloc_func: str
    alloc_span: Optional[SourceSpan]
    alloc_call_stack: Tuple[CallFrameInfo, ...]
    referenced_by_block_id: Optional[int] = None
    via_interior_pointer: bool = False

    def format_call_stack(self) -> str:
        if not self.alloc_call_stack:
            return self.alloc_func
        return " -> ".join(frame.format_short() for frame in self.alloc_call_stack)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "classification": self.classification.value,
            "block_id": self.block_id,
            "size_bytes": self.size_bytes,
            "base_addr": f"0x{self.base_addr:x}",
            "alloc_thread": self.alloc_thread,
            "alloc_func": self.alloc_func,
            "alloc_location": self.alloc_span.format_short() if self.alloc_span else None,
            "alloc_call_stack": [f.format_short() for f in self.alloc_call_stack],
            "referenced_by_block_id": self.referenced_by_block_id,
            "via_interior_pointer": self.via_interior_pointer,
        }


@dataclass
class HeapSummary:
    """Aggregated heap statistics and leak classification counters."""

    total_allocations: int = 0
    total_frees: int = 0
    total_bytes_allocated: int = 0
    total_bytes_freed: int = 0
    peak_live_bytes: int = 0
    current_live_bytes: int = 0
    current_live_blocks: int = 0
    definitely_lost_blocks: int = 0
    definitely_lost_bytes: int = 0
    indirectly_lost_blocks: int = 0
    indirectly_lost_bytes: int = 0
    possibly_lost_blocks: int = 0
    possibly_lost_bytes: int = 0
    still_reachable_blocks: int = 0
    still_reachable_bytes: int = 0
    leak_records: List[LeakRecord] = field(default_factory=list)

    @property
    def total_leaked_bytes(self) -> int:
        return self.definitely_lost_bytes + self.indirectly_lost_bytes

    @property
    def total_potential_leaked_bytes(self) -> int:
        return self.possibly_lost_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_allocations": self.total_allocations,
            "total_frees": self.total_frees,
            "total_bytes_allocated": self.total_bytes_allocated,
            "total_bytes_freed": self.total_bytes_freed,
            "peak_live_bytes": self.peak_live_bytes,
            "current_live_bytes": self.current_live_bytes,
            "current_live_blocks": self.current_live_blocks,
            "definitely_lost_blocks": self.definitely_lost_blocks,
            "definitely_lost_bytes": self.definitely_lost_bytes,
            "indirectly_lost_blocks": self.indirectly_lost_blocks,
            "indirectly_lost_bytes": self.indirectly_lost_bytes,
            "possibly_lost_blocks": self.possibly_lost_blocks,
            "possibly_lost_bytes": self.possibly_lost_bytes,
            "still_reachable_blocks": self.still_reachable_blocks,
            "still_reachable_bytes": self.still_reachable_bytes,
            "leak_records": [r.to_dict() for r in self.leak_records],
        }

    # Mapping-like compatibility for dictionary assertions
    def keys(self) -> Iterable[str]:
        return self.to_dict().keys()

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key not in d:
            raise KeyError(key)
        return d[key]


@dataclass
class HeapLeakReport:
    """Result of end-of-execution mark-sweep root-set reachability leak analysis."""

    summary: HeapSummary
    records: List[LeakRecord]
    diagnostics: List[Diagnostic] = field(default_factory=list)


class ShadowHeap:
    """Segmented virtual address space with redzones, byte init bits, quarantine, and GC leak finder."""

    # Each region owns an isolated 16 TiB virtual address window (bits 47..44 identify region)
    _REGION_BASE: Dict[BlockKind, int] = {
        BlockKind.FUNCTION: 0x4000_0000_0000,
        BlockKind.GLOBAL: 0x5000_0000_0000,
        BlockKind.STRING: 0x5000_0000_0000,
        BlockKind.HEAP: 0x6000_0000_0000,
        BlockKind.STACK: 0x7000_0000_0000,
    }
    _REGION_TAG_MAP: Dict[int, BlockKind] = {
        0x4: BlockKind.FUNCTION,
        0x5: BlockKind.GLOBAL,
        0x6: BlockKind.HEAP,
        0x7: BlockKind.STACK,
    }
    _ADDR_ALIGN = 16
    _INTER_BLOCK_GAP = 16
    _NULL_GUARD_LIMIT = 0x10000  # Catches NULL + field-offset dereferences

    def __init__(
        self,
        redzone_bytes: int = 16,
        quarantine_size: int = 64,
        pointer_size: int = 8,
        max_alloc_bytes: int = 256 * 1024 * 1024,
        max_retired_metadata: int = 50_000,
        active_lock_checker: Optional[Callable[[int, int], Optional[str]]] = None,
    ) -> None:
        self.redzone_bytes = max(0, redzone_bytes)
        self.quarantine_size = max(1, quarantine_size)
        self.pointer_size = pointer_size
        self.max_alloc_bytes = max_alloc_bytes
        self.max_retired_metadata = max_retired_metadata
        self.active_lock_checker = active_lock_checker

        self._next_block_id = 1
        self._next_addr: Dict[BlockKind, int] = {
            BlockKind.FUNCTION: self._REGION_BASE[BlockKind.FUNCTION] + 0x1000,
            BlockKind.GLOBAL: self._REGION_BASE[BlockKind.GLOBAL] + 0x1000,
            BlockKind.HEAP: self._REGION_BASE[BlockKind.HEAP] + 0x1000,
            BlockKind.STACK: self._REGION_BASE[BlockKind.STACK] + 0x1000,
        }
        # Sorted by seg_start within each region bucket (monotonically appended -> O(1) insert, O(log N) lookup)
        self._seg_starts: Dict[BlockKind, List[int]] = {
            BlockKind.FUNCTION: [],
            BlockKind.GLOBAL: [],
            BlockKind.HEAP: [],
            BlockKind.STACK: [],
        }
        self._seg_blocks: Dict[BlockKind, List[MemoryBlock]] = {
            BlockKind.FUNCTION: [],
            BlockKind.GLOBAL: [],
            BlockKind.HEAP: [],
            BlockKind.STACK: [],
        }

        self._blocks_by_id: Dict[int, MemoryBlock] = {}
        self._live_heap_blocks: Dict[int, MemoryBlock] = {}
        self._live_global_blocks: Dict[int, MemoryBlock] = {}
        self._live_stack_blocks: Dict[int, MemoryBlock] = {}
        self._quarantine: Deque[int] = deque()
        self._retired_non_quarantined: Deque[int] = deque()

        # Accounting
        self.total_allocations = 0
        self.total_frees = 0
        self.total_bytes_allocated = 0
        self.total_bytes_freed = 0
        self.peak_live_bytes = 0
        self.current_live_bytes = 0

    @staticmethod
    def _bucket_for_kind(kind: BlockKind) -> BlockKind:
        return BlockKind.GLOBAL if kind == BlockKind.STRING else kind

    @classmethod
    def _align_up(cls, val: int, align: int = _ADDR_ALIGN) -> int:
        if align <= 1:
            return val
        rem = val % align
        return val if rem == 0 else val + (align - rem)

    def _allocate_block(
        self,
        kind: BlockKind,
        size: int,
        initialized: bool,
        alloc_thread: str = "main",
        alloc_func: str = "<global>",
        alloc_span: Optional[SourceSpan] = None,
        alloc_call_stack: Tuple[CallFrameInfo, ...] = (),
        name: str = "",
        is_const: bool = False,
    ) -> MemoryBlock:
        bucket = self._bucket_for_kind(kind)
        rz = 0 if kind == BlockKind.FUNCTION else self.redzone_bytes
        cur = self._next_addr[bucket]
        base_addr = self._align_up(cur + rz)
        seg_start = base_addr - rz
        seg_end = base_addr + size + rz
        self._next_addr[bucket] = self._align_up(seg_end + self._INTER_BLOCK_GAP)

        block_id = self._next_block_id
        self._next_block_id += 1
        data = bytearray(size)
        init_shadow = bytearray(b"\x01" * size) if initialized else bytearray(size)

        blk = MemoryBlock(
            block_id=block_id,
            kind=kind,
            state=BlockState.LIVE,
            base_addr=base_addr,
            size=size,
            redzone_bytes=rz,
            data=data,
            init_shadow=init_shadow,
            alloc_thread=alloc_thread,
            alloc_func=alloc_func,
            alloc_span=alloc_span,
            alloc_call_stack=alloc_call_stack,
            name=name,
            is_const=is_const,
        )

        self._blocks_by_id[block_id] = blk
        self._seg_starts[bucket].append(seg_start)
        self._seg_blocks[bucket].append(blk)

        if kind == BlockKind.HEAP:
            self._live_heap_blocks[block_id] = blk
            self.total_allocations += 1
            self.total_bytes_allocated += size
            self.current_live_bytes += size
            if self.current_live_bytes > self.peak_live_bytes:
                self.peak_live_bytes = self.current_live_bytes
        elif kind == BlockKind.GLOBAL:
            self._live_global_blocks[block_id] = blk
        elif kind == BlockKind.STACK:
            self._live_stack_blocks[block_id] = blk

        return blk

    def lookup_block(self, addr: int) -> Optional[MemoryBlock]:
        """O(log N) lookup of the MemoryBlock whose segment [base - rz, base + size + rz) covers addr."""
        if addr < self._NULL_GUARD_LIMIT:
            return None
        tag = addr >> 44
        bucket = self._REGION_TAG_MAP.get(tag)
        if bucket is None:
            return None
        starts = self._seg_starts[bucket]
        if not starts:
            return None
        idx = bisect_right(starts, addr) - 1
        if idx < 0:
            return None
        blk = self._seg_blocks[bucket][idx]
        if blk.contains_segment(addr):
            return blk
        return None

    def lookup_block_payload(self, addr: int) -> Optional[MemoryBlock]:
        """Return block only if addr lies strictly inside its payload [base, base + size)."""
        blk = self.lookup_block(addr)
        if blk is not None and blk.contains_payload(addr):
            return blk
        return None

    def get_block(self, block_id: int) -> Optional[MemoryBlock]:
        return self._blocks_by_id.get(block_id)

    def alloc_function_handle(self, func_name: str) -> MemoryBlock:
        blk = self._allocate_block(
            kind=BlockKind.FUNCTION,
            size=self.pointer_size,
            initialized=True,
            alloc_func=func_name,
            name=func_name,
            is_const=True,
        )
        # Store self-address so C function-pointer dereference (*fp) yields the same function address
        mask = (1 << (self.pointer_size * 8)) - 1
        blk.data[: self.pointer_size] = (blk.base_addr & mask).to_bytes(
            self.pointer_size, byteorder="little", signed=False
        )
        return blk

    def alloc_global(
        self,
        name: str,
        size: int,
        span: Optional[SourceSpan] = None,
        is_const: bool = False,
        is_string: bool = False,
    ) -> MemoryBlock:
        kind = BlockKind.STRING if is_string else BlockKind.GLOBAL
        return self._allocate_block(
            kind=kind,
            size=max(0, size),
            initialized=True,  # C globals/static storage & strings are zero/const initialized
            alloc_thread="<init>",
            alloc_func="<global>",
            alloc_span=span,
            name=name,
            is_const=is_const,
        )

    def alloc_stack(
        self,
        size: int,
        name: str = "",
        thread_name: str = "main",
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
        call_stack: Tuple[CallFrameInfo, ...] = (),
        initialized: bool = False,
    ) -> MemoryBlock:
        return self._allocate_block(
            kind=BlockKind.STACK,
            size=max(0, size),
            initialized=initialized,
            alloc_thread=thread_name,
            alloc_func=func_name,
            alloc_span=span,
            alloc_call_stack=call_stack,
            name=name,
        )

    def pop_stack_frame(
        self,
        block_ids: Sequence[int],
        thread_name: str,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> List[MemoryViolation]:
        """Invalidate stack allocations belonging to a returning call frame."""
        violations: List[MemoryViolation] = []
        for bid in block_ids:
            blk = self._live_stack_blocks.pop(bid, None)
            if blk is None:
                continue
            if self.active_lock_checker is not None and blk.size > 0:
                held_msg = self.active_lock_checker(blk.base_addr, blk.size)
                if held_msg is not None:
                    violations.append(
                        MemoryViolation(
                            category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                            severity=BugSeverity.HIGH,
                            message=(
                                f"Stack frame '{func_name}' exited while lock in local '{blk.name or 'alloca'}' "
                                f"was still held ({held_msg})"
                            ),
                            addr=blk.base_addr,
                            access_size=blk.size,
                            block=blk,
                            thread_name=thread_name,
                            function_name=func_name,
                            span=span,
                            remediation="Unlock mutex/rwlock before returning from the defining stack frame.",
                        )
                    )
            blk.state = BlockState.FREED_STACK
            blk.free_thread = thread_name
            blk.free_func = func_name
            blk.free_span = span
            blk.release_payload_storage()
            self._record_retired_metadata(bid)
        return violations

    def malloc(
        self,
        size: int,
        thread_name: str = "main",
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
        call_stack: Tuple[CallFrameInfo, ...] = (),
    ) -> Tuple[int, Optional[MemoryViolation]]:
        if size < 0 or size > self.max_alloc_bytes:
            return 0, MemoryViolation(
                category=BugCategory.ALLOC_SIZE_OVERFLOW,
                severity=BugSeverity.HIGH,
                message=f"Invalid or overflowing malloc size ({size} bytes) in '{func_name}'",
                addr=0,
                access_size=0,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                remediation="Validate allocation size against positive bounds before calling malloc().",
                metadata={"requested_bytes": size},
            )
        blk = self._allocate_block(
            kind=BlockKind.HEAP,
            size=size,
            initialized=False,
            alloc_thread=thread_name,
            alloc_func=func_name,
            alloc_span=span,
            alloc_call_stack=call_stack,
            name=f"heap#{self._next_block_id}",
        )
        return blk.base_addr, None

    def calloc(
        self,
        nmemb: int,
        elem_size: int,
        thread_name: str = "main",
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
        call_stack: Tuple[CallFrameInfo, ...] = (),
    ) -> Tuple[int, Optional[MemoryViolation]]:
        if nmemb < 0 or elem_size < 0:
            return 0, MemoryViolation(
                category=BugCategory.ALLOC_SIZE_OVERFLOW,
                severity=BugSeverity.HIGH,
                message=f"Negative calloc arguments ({nmemb}, {elem_size}) in '{func_name}'",
                addr=0,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                remediation="Ensure nmemb and size passed to calloc() are non-negative.",
            )
        total = nmemb * elem_size
        if total > self.max_alloc_bytes:
            return 0, MemoryViolation(
                category=BugCategory.ALLOC_SIZE_OVERFLOW,
                severity=BugSeverity.HIGH,
                message=f"Integer multiplication overflow in calloc({nmemb}, {elem_size}) = {total} bytes",
                addr=0,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                remediation="Guard calloc(nmemb, size) multiplication against integer overflow.",
                metadata={"nmemb": nmemb, "elem_size": elem_size},
            )
        blk = self._allocate_block(
            kind=BlockKind.HEAP,
            size=total,
            initialized=True,
            alloc_thread=thread_name,
            alloc_func=func_name,
            alloc_span=span,
            alloc_call_stack=call_stack,
            name=f"calloc#{self._next_block_id}",
        )
        return blk.base_addr, None

    def free(
        self,
        addr: int,
        thread_name: str = "main",
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
    ) -> Optional[MemoryViolation]:
        if addr == 0:
            return None

        blk = self.lookup_block(addr)
        if blk is None:
            return MemoryViolation(
                category=BugCategory.INVALID_FREE,
                severity=BugSeverity.CRITICAL,
                message=f"Invalid free(0x{addr:x}): pointer does not reference any allocated block",
                addr=addr,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                remediation="Only pass pointers returned by malloc/calloc/realloc (or NULL) to free().",
            )

        if blk.kind != BlockKind.HEAP:
            return MemoryViolation(
                category=BugCategory.INVALID_FREE,
                severity=BugSeverity.CRITICAL,
                message=(
                    f"Invalid free(0x{addr:x}): pointer refers to {blk.kind.value} storage "
                    f"'{blk.name or blk.alloc_func}', not heap memory"
                ),
                addr=addr,
                block=blk,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                secondary_spans=[("allocated here", blk.alloc_span)] if blk.alloc_span else [],
                remediation="Do not pass stack, global, or string-literal pointers to free().",
            )

        if addr != blk.base_addr:
            sec: List[Tuple[str, SourceSpan]] = []
            if blk.alloc_span is not None:
                sec.append(("allocated here", blk.alloc_span))
            if blk.free_span is not None:
                sec.append(("freed here", blk.free_span))
            return MemoryViolation(
                category=BugCategory.INVALID_FREE,
                severity=BugSeverity.CRITICAL,
                message=(
                    f"Invalid free(0x{addr:x}): pointer is offset by {addr - blk.base_addr} bytes "
                    f"from heap block base 0x{blk.base_addr:x}"
                ),
                addr=addr,
                block=blk,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                secondary_spans=sec,
                remediation="Preserve the base pointer returned by malloc/calloc/realloc when calling free().",
            )

        if blk.state == BlockState.FREED_HEAP:
            sec = []
            if blk.free_span is not None:
                sec.append((f"previously freed in '{blk.free_func}'", blk.free_span))
            if blk.alloc_span is not None:
                sec.append((f"originally allocated in '{blk.alloc_func}'", blk.alloc_span))
            return MemoryViolation(
                category=BugCategory.DOUBLE_FREE,
                severity=BugSeverity.CRITICAL,
                message=(
                    f"Double free of {blk.size}-byte heap block at 0x{addr:x} "
                    f"(previously freed in '{blk.free_func or '?'}')"
                ),
                addr=addr,
                access_size=blk.size,
                block=blk,
                thread_name=thread_name,
                function_name=func_name,
                span=span,
                secondary_spans=sec,
                remediation="Set freed pointers to NULL immediately after free() and ensure single ownership.",
                metadata={"block_id": blk.block_id, "size_bytes": blk.size},
            )

        # Check if any active synchronization object residing in this heap block is currently held
        lock_violation: Optional[MemoryViolation] = None
        if self.active_lock_checker is not None and blk.size > 0:
            held_msg = self.active_lock_checker(blk.base_addr, blk.size)
            if held_msg is not None:
                lock_violation = MemoryViolation(
                    category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                    severity=BugSeverity.HIGH,
                    message=f"Heap block 0x{addr:x} freed while synchronization primitive is still held ({held_msg})",
                    addr=addr,
                    access_size=blk.size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=func_name,
                    span=span,
                    secondary_spans=[("allocated here", blk.alloc_span)] if blk.alloc_span else [],
                    remediation="Ensure all locks embedded in a heap object are unlocked and destroyed before free().",
                )

        blk.state = BlockState.FREED_HEAP
        blk.free_thread = thread_name
        blk.free_func = func_name
        blk.free_span = span
        self._live_heap_blocks.pop(blk.block_id, None)
        self.total_frees += 1
        self.total_bytes_freed += blk.size
        self.current_live_bytes = max(0, self.current_live_bytes - blk.size)

        self._quarantine.append(blk.block_id)
        while len(self._quarantine) > self.quarantine_size:
            evicted_id = self._quarantine.popleft()
            evicted = self._blocks_by_id.get(evicted_id)
            if evicted is not None:
                evicted.release_payload_storage()
                self._record_retired_metadata(evicted_id)

        return lock_violation

    def realloc(
        self,
        addr: int,
        new_size: int,
        thread_name: str = "main",
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
        call_stack: Tuple[CallFrameInfo, ...] = (),
    ) -> Tuple[int, List[MemoryViolation]]:
        violations: List[MemoryViolation] = []
        if addr == 0:
            new_addr, vio = self.malloc(new_size, thread_name, func_name, span, call_stack)
            if vio is not None:
                violations.append(vio)
            return new_addr, violations

        if new_size == 0:
            vio = self.free(addr, thread_name, func_name, span)
            if vio is not None:
                violations.append(vio)
            return 0, violations

        if new_size < 0 or new_size > self.max_alloc_bytes:
            violations.append(
                MemoryViolation(
                    category=BugCategory.ALLOC_SIZE_OVERFLOW,
                    severity=BugSeverity.HIGH,
                    message=f"Invalid realloc size ({new_size} bytes) in '{func_name}'",
                    addr=addr,
                    thread_name=thread_name,
                    function_name=func_name,
                    span=span,
                    remediation="Validate target size before calling realloc().",
                )
            )
            return 0, violations

        old_blk = self.lookup_block(addr)
        if old_blk is None or old_blk.kind != BlockKind.HEAP or addr != old_blk.base_addr:
            vio = self.free(addr, thread_name, func_name, span)
            if vio is not None:
                violations.append(vio)
            return 0, violations

        if old_blk.state == BlockState.FREED_HEAP:
            sec: List[Tuple[str, SourceSpan]] = []
            if old_blk.free_span is not None:
                sec.append(("freed here", old_blk.free_span))
            violations.append(
                MemoryViolation(
                    category=BugCategory.USE_AFTER_FREE,
                    severity=BugSeverity.CRITICAL,
                    message=f"realloc() called on already-freed heap block 0x{addr:x}",
                    addr=addr,
                    block=old_blk,
                    thread_name=thread_name,
                    function_name=func_name,
                    span=span,
                    secondary_spans=sec,
                    remediation="Do not pass freed pointers to realloc().",
                )
            )
            return 0, violations

        new_addr, alloc_vio = self.malloc(new_size, thread_name, func_name, span, call_stack)
        if alloc_vio is not None:
            violations.append(alloc_vio)
            return 0, violations

        new_blk = self.lookup_block(new_addr)
        assert new_blk is not None
        copy_n = min(old_blk.size, new_size)
        if copy_n > 0:
            new_blk.data[:copy_n] = old_blk.data[:copy_n]
            new_blk.init_shadow[:copy_n] = old_blk.init_shadow[:copy_n]
            for off in old_blk.pointer_offsets:
                if off + self.pointer_size <= copy_n:
                    new_blk.pointer_offsets.add(off)

        free_vio = self.free(addr, thread_name, func_name, span)
        if free_vio is not None:
            violations.append(free_vio)
        return new_addr, violations

    def _record_retired_metadata(self, block_id: int) -> None:
        self._retired_non_quarantined.append(block_id)
        while len(self._retired_non_quarantined) > self.max_retired_metadata:
            old_id = self._retired_non_quarantined.popleft()
            self._blocks_by_id.pop(old_id, None)

    def validate_access(
        self,
        addr: int,
        size: int,
        is_write: bool,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        check_init: bool = True,
    ) -> Tuple[Optional[MemoryBlock], List[MemoryViolation]]:
        """Validate spatial bounds, temporal liveness, NULL safety, and byte initialization."""
        if size <= 0:
            return self.lookup_block(addr), []

        if 0 <= addr < self._NULL_GUARD_LIMIT:
            op = "write to" if is_write else "read from"
            return None, [
                MemoryViolation(
                    category=BugCategory.NULL_DEREFERENCE,
                    severity=BugSeverity.CRITICAL,
                    message=f"NULL pointer dereference on {op} address 0x{addr:x} ({size} bytes)",
                    addr=addr,
                    access_size=size,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    remediation="Check pointer against NULL before dereferencing.",
                )
            ]

        blk = self.lookup_block(addr)
        if blk is None and provenance_block_id is not None:
            blk = self._blocks_by_id.get(provenance_block_id)

        if blk is None:
            op = "write" if is_write else "read"
            return None, [
                MemoryViolation(
                    category=BugCategory.BUFFER_OVERFLOW,
                    severity=BugSeverity.CRITICAL,
                    message=f"Out-of-bounds memory {op} at unmapped address 0x{addr:x} ({size} bytes)",
                    addr=addr,
                    access_size=size,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    remediation="Ensure pointer arithmetic and array indices stay within allocated bounds.",
                )
            ]

        if blk.state == BlockState.FREED_HEAP:
            op = "write to" if is_write else "read from"
            sec: List[Tuple[str, SourceSpan]] = []
            if blk.free_span is not None:
                sec.append((f"freed in '{blk.free_func}'", blk.free_span))
            if blk.alloc_span is not None:
                sec.append((f"allocated in '{blk.alloc_func}'", blk.alloc_span))
            return blk, [
                MemoryViolation(
                    category=BugCategory.USE_AFTER_FREE,
                    severity=BugSeverity.CRITICAL,
                    message=(
                        f"Use-after-free on {op} 0x{addr:x} ({size} bytes) inside freed "
                        f"{blk.size}-byte heap block 0x{blk.base_addr:x}"
                    ),
                    addr=addr,
                    access_size=size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    secondary_spans=sec,
                    remediation="Do not dereference pointers after their backing heap allocation has been freed.",
                )
            ]

        if blk.state == BlockState.FREED_STACK:
            op = "write to" if is_write else "read from"
            sec = []
            if blk.alloc_span is not None:
                sec.append((f"stack variable '{blk.name or '?'}' defined here", blk.alloc_span))
            if blk.free_span is not None:
                sec.append((f"frame '{blk.free_func}' returned here", blk.free_span))
            return blk, [
                MemoryViolation(
                    category=BugCategory.DANGLING_STACK_RETURN,
                    severity=BugSeverity.CRITICAL,
                    message=(
                        f"Dangling stack pointer dereference on {op} 0x{addr:x} ({size} bytes): "
                        f"stack frame '{blk.alloc_func}' has already returned"
                    ),
                    addr=addr,
                    access_size=size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    secondary_spans=sec,
                    remediation="Do not retain or return addresses of local stack variables beyond function lifetime.",
                )
            ]

        if addr < blk.base_addr:
            underflow = blk.base_addr - addr
            op = "write" if is_write else "read"
            return blk, [
                MemoryViolation(
                    category=BugCategory.BUFFER_UNDERFLOW,
                    severity=BugSeverity.CRITICAL,
                    message=(
                        f"Buffer underflow on {op} at 0x{addr:x} ({underflow} bytes before start of "
                        f"{blk.size}-byte {blk.kind.value} block '{blk.name or blk.alloc_func}')"
                    ),
                    addr=addr,
                    access_size=size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    secondary_spans=[("allocated here", blk.alloc_span)] if blk.alloc_span else [],
                    remediation="Validate negative or decremented pointer offsets before memory access.",
                )
            ]

        if addr + size > blk.payload_end:
            overflow = (addr + size) - blk.payload_end
            op = "write" if is_write else "read"
            return blk, [
                MemoryViolation(
                    category=BugCategory.BUFFER_OVERFLOW,
                    severity=BugSeverity.CRITICAL,
                    message=(
                        f"Buffer overflow on {op} at 0x{addr:x} ({size} bytes; {overflow} bytes past end of "
                        f"{blk.size}-byte {blk.kind.value} block '{blk.name or blk.alloc_func}')"
                    ),
                    addr=addr,
                    access_size=size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    secondary_spans=[("allocated here", blk.alloc_span)] if blk.alloc_span else [],
                    remediation="Ensure buffer indices and copy sizes do not exceed the allocated block size.",
                )
            ]

        if is_write and blk.is_const and blk.kind == BlockKind.STRING:
            return blk, [
                MemoryViolation(
                    category=BugCategory.BUFFER_OVERFLOW,
                    severity=BugSeverity.HIGH,
                    message=f"Attempted write to read-only string literal at 0x{addr:x}",
                    addr=addr,
                    access_size=size,
                    block=blk,
                    thread_name=thread_name,
                    function_name=function_name,
                    span=span,
                    remediation="Treat string literals as immutable const char arrays.",
                )
            ]

        if not is_write and check_init:
            off = addr - blk.base_addr
            if 0 in blk.init_shadow[off : off + size]:
                return blk, [
                    MemoryViolation(
                        category=BugCategory.UNINITIALIZED_READ,
                        severity=BugSeverity.HIGH,
                        message=(
                            f"Uninitialized memory read of {size} bytes at offset +{off} of "
                            f"{blk.kind.value} block '{blk.name or blk.alloc_func}'"
                        ),
                        addr=addr,
                        access_size=size,
                        block=blk,
                        thread_name=thread_name,
                        function_name=function_name,
                        span=span,
                        secondary_spans=[("allocated here", blk.alloc_span)] if blk.alloc_span else [],
                        remediation="Initialize variables and heap allocations (e.g., calloc/memset) before reading.",
                    )
                ]

        return blk, []

    def read_bytes(
        self,
        addr: int,
        size: int,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        check_init: bool = True,
    ) -> Tuple[bytes, List[MemoryViolation]]:
        if size <= 0:
            return b"", []
        blk, vios = self.validate_access(
            addr=addr,
            size=size,
            is_write=False,
            thread_name=thread_name,
            function_name=function_name,
            span=span,
            provenance_block_id=provenance_block_id,
            check_init=check_init,
        )
        # Allow reading uninitialized bytes cleanly if only UNINITIALIZED_READ was reported
        fatal = [v for v in vios if v.category != BugCategory.UNINITIALIZED_READ]
        if fatal or blk is None:
            return bytes(size), vios
        off = addr - blk.base_addr
        return bytes(blk.data[off : off + size]), vios

    def write_bytes(
        self,
        addr: int,
        raw: bytes,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        is_pointer_write: bool = False,
        mark_initialized: bool = True,
    ) -> List[MemoryViolation]:
        size = len(raw)
        if size <= 0:
            return []
        blk, vios = self.validate_access(
            addr=addr,
            size=size,
            is_write=True,
            thread_name=thread_name,
            function_name=function_name,
            span=span,
            provenance_block_id=provenance_block_id,
            check_init=False,
        )
        if vios or blk is None:
            return vios
        off = addr - blk.base_addr
        blk.data[off : off + size] = raw
        if mark_initialized:
            blk.init_shadow[off : off + size] = b"\x01" * size
        if is_pointer_write and size == self.pointer_size:
            blk.pointer_offsets.add(off)
        elif size >= self.pointer_size:
            # Overwriting an existing pointer slot with non-pointer data removes stale offset hint
            blk.pointer_offsets.discard(off)
        return []

    def read_int(
        self,
        addr: int,
        size: int,
        signed: bool,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        check_init: bool = True,
    ) -> Tuple[int, List[MemoryViolation]]:
        raw, vios = self.read_bytes(
            addr, size, thread_name, function_name, span, provenance_block_id, check_init
        )
        if not raw:
            return 0, vios
        return int.from_bytes(raw, byteorder="little", signed=signed), vios

    def write_int(
        self,
        addr: int,
        value: int,
        size: int,
        signed: bool = False,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        is_pointer_write: bool = False,
    ) -> List[MemoryViolation]:
        if size <= 0:
            return []
        mask = (1 << (size * 8)) - 1
        raw = (int(value) & mask).to_bytes(size, byteorder="little", signed=False)
        return self.write_bytes(
            addr=addr,
            raw=raw,
            thread_name=thread_name,
            function_name=function_name,
            span=span,
            provenance_block_id=provenance_block_id,
            is_pointer_write=is_pointer_write,
        )

    def read_float(
        self,
        addr: int,
        size: int,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
    ) -> Tuple[float, List[MemoryViolation]]:
        raw, vios = self.read_bytes(addr, size, thread_name, function_name, span, provenance_block_id)
        fmt = "<f" if size == 4 else "<d"
        if len(raw) != (4 if size == 4 else 8):
            return 0.0, vios
        return float(struct.unpack(fmt, raw)[0]), vios

    def write_float(
        self,
        addr: int,
        value: float,
        size: int,
        thread_name: str = "main",
        function_name: str = "<global>",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
    ) -> List[MemoryViolation]:
        fmt = "<f" if size == 4 else "<d"
        raw = struct.pack(fmt, float(value))
        return self.write_bytes(addr, raw, thread_name, function_name, span, provenance_block_id)

    def memset(
        self,
        addr: int,
        byte_val: int,
        size: int,
        thread_name: str = "main",
        function_name: str = "main",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
    ) -> List[MemoryViolation]:
        if size <= 0:
            return []
        fill = bytes([byte_val & 0xFF]) * size
        return self.write_bytes(addr, fill, thread_name, function_name, span, provenance_block_id)

    def memcpy(
        self,
        dst_addr: int,
        src_addr: int,
        size: int,
        allow_overlap: bool = False,
        thread_name: str = "main",
        function_name: str = "main",
        span: Optional[SourceSpan] = None,
        dst_prov: Optional[int] = None,
        src_prov: Optional[int] = None,
    ) -> List[MemoryViolation]:
        if size <= 0:
            return []
        src_blk, src_vios = self.validate_access(
            src_addr, size, is_write=False, thread_name=thread_name,
            function_name=function_name, span=span, provenance_block_id=src_prov, check_init=False,
        )
        dst_blk, dst_vios = self.validate_access(
            dst_addr, size, is_write=True, thread_name=thread_name,
            function_name=function_name, span=span, provenance_block_id=dst_prov, check_init=False,
        )
        vios = [*src_vios, *dst_vios]
        if vios or src_blk is None or dst_blk is None:
            return vios

        s_off = src_addr - src_blk.base_addr
        d_off = dst_addr - dst_blk.base_addr
        # Snapshot before writing to handle overlapping memmove cleanly
        payload = bytes(src_blk.data[s_off : s_off + size])
        shadow = bytes(src_blk.init_shadow[s_off : s_off + size])

        dst_blk.data[d_off : d_off + size] = payload
        dst_blk.init_shadow[d_off : d_off + size] = shadow

        # Preserve pointer offsets across struct/array memcpy
        copied_ptrs = {
            d_off + (p_off - s_off)
            for p_off in src_blk.pointer_offsets
            if s_off <= p_off and p_off + self.pointer_size <= s_off + size
        }
        dst_blk.pointer_offsets = {
            p_off
            for p_off in dst_blk.pointer_offsets
            if not (d_off <= p_off < d_off + size)
        } | copied_ptrs
        return []

    def read_c_string(
        self,
        addr: int,
        thread_name: str = "main",
        function_name: str = "main",
        span: Optional[SourceSpan] = None,
        provenance_block_id: Optional[int] = None,
        max_len: int = 65536,
    ) -> Tuple[str, int, List[MemoryViolation]]:
        """Read a NUL-terminated string byte-by-byte with full bounds/init validation."""
        chars: List[int] = []
        for idx in range(max_len):
            raw, vios = self.read_bytes(
                addr + idx, 1, thread_name, function_name, span, provenance_block_id, check_init=True
            )
            if vios:
                return "", idx, vios
            b = raw[0]
            if b == 0:
                return bytes(chars).decode("utf-8", errors="replace"), idx, []
            chars.append(b)
        return bytes(chars).decode("utf-8", errors="replace"), max_len, []

    def _scan_block_pointers(self, blk: MemoryBlock) -> Tuple[Set[int], Set[int]]:
        """Scan initialized pointer-sized slots of a live block into (start_targets, interior_targets)."""
        start_targets: Set[int] = set()
        interior_targets: Set[int] = set()
        psize = self.pointer_size
        if blk.size < psize:
            return start_targets, interior_targets

        offsets: Set[int] = set(range(0, blk.size - psize + 1, psize))
        for p_off in blk.pointer_offsets:
            if 0 <= p_off <= blk.size - psize:
                offsets.add(p_off)

        data = blk.data
        shadow = blk.init_shadow
        for off in offsets:
            if 0 in shadow[off : off + psize]:
                continue
            val = int.from_bytes(data[off : off + psize], byteorder="little", signed=False)
            self._classify_candidate_pointer(val, start_targets, interior_targets)
        return start_targets, interior_targets

    def _classify_candidate_pointer(
        self,
        ptr_val: int,
        start_targets: Set[int],
        interior_targets: Set[int],
    ) -> None:
        if ptr_val < self._REGION_BASE[BlockKind.HEAP]:
            return
        if (ptr_val >> 44) != 0x6:
            return
        target = self.lookup_block_payload(ptr_val)
        if target is None or target.kind != BlockKind.HEAP or target.state != BlockState.LIVE:
            return
        if ptr_val == target.base_addr:
            start_targets.add(target.block_id)
        else:
            interior_targets.add(target.block_id)

    def analyze_leaks(
        self,
        active_root_values: Sequence[int] = (),
        extra_root_blocks: Sequence[MemoryBlock] = (),
    ) -> HeapLeakReport:
        """Perform end-of-execution mark-sweep reachability analysis over live heap blocks.

        Roots consist of:
        - All live GLOBAL blocks (initialized pointers)
        - All active STACK blocks (e.g. if interrupted mid-execution or deadlocked)
        - All live SSA register values passed via `active_root_values`
        """
        summary = HeapSummary(
            total_allocations=self.total_allocations,
            total_frees=self.total_frees,
            total_bytes_allocated=self.total_bytes_allocated,
            total_bytes_freed=self.total_bytes_freed,
            peak_live_bytes=self.peak_live_bytes,
            current_live_bytes=self.current_live_bytes,
            current_live_blocks=len(self._live_heap_blocks),
        )

        if not self._live_heap_blocks:
            return HeapLeakReport(summary=summary, records=[], diagnostics=[])

        root_starts: Set[int] = set()
        root_interiors: Set[int] = set()

        for val in active_root_values:
            self._classify_candidate_pointer(val, root_starts, root_interiors)

        root_blocks: List[MemoryBlock] = [
            *self._live_global_blocks.values(),
            *self._live_stack_blocks.values(),
            *extra_root_blocks,
        ]
        for rblk in root_blocks:
            s_t, i_t = self._scan_block_pointers(rblk)
            root_starts.update(s_t)
            root_interiors.update(i_t)

        # Build heap-to-heap pointer adjacency graph
        heap_starts: Dict[int, Set[int]] = {}
        heap_interiors: Dict[int, Set[int]] = {}
        for bid, hblk in self._live_heap_blocks.items():
            s_t, i_t = self._scan_block_pointers(hblk)
            heap_starts[bid] = s_t
            heap_interiors[bid] = i_t

        # 1. STILL_REACHABLE: reachable from roots following exact start-of-block pointers
        still_reachable: Set[int] = set()
        q: Deque[int] = deque()
        for bid in sorted(root_starts):
            if bid in self._live_heap_blocks and bid not in still_reachable:
                still_reachable.add(bid)
                q.append(bid)
        while q:
            cur = q.popleft()
            for nxt in sorted(heap_starts.get(cur, ())):
                if nxt in self._live_heap_blocks and nxt not in still_reachable:
                    still_reachable.add(nxt)
                    q.append(nxt)

        # 2. POSSIBLY_LOST: not still_reachable, reachable via at least one interior pointer
        possibly_lost: Set[int] = set()
        possible_seed = set(root_interiors)
        for bid in still_reachable:
            possible_seed.update(heap_interiors.get(bid, ()))
        pq: Deque[int] = deque()
        for bid in sorted(possible_seed):
            if bid in self._live_heap_blocks and bid not in still_reachable and bid not in possibly_lost:
                possibly_lost.add(bid)
                pq.append(bid)
        while pq:
            cur = pq.popleft()
            neighbors = heap_starts.get(cur, set()) | heap_interiors.get(cur, set())
            for nxt in sorted(neighbors):
                if nxt in self._live_heap_blocks and nxt not in still_reachable and nxt not in possibly_lost:
                    possibly_lost.add(nxt)
                    pq.append(nxt)

        # 3. DEFINITELY_LOST vs INDIRECTLY_LOST over remaining unreached heap blocks
        unreached: Set[int] = set(self._live_heap_blocks.keys()) - still_reachable - possibly_lost
        unreached_edges: Dict[int, Set[int]] = {}
        indegree: Dict[int, int] = {bid: 0 for bid in unreached}
        for u in unreached:
            targets = (heap_starts.get(u, set()) | heap_interiors.get(u, set())) & unreached
            targets.discard(u)
            unreached_edges[u] = targets
            for v in targets:
                indegree[v] += 1

        definitely_lost: Set[int] = set()
        indirectly_lost: Set[int] = set()
        parent_of: Dict[int, int] = {}

        # First mark acyclic lost roots (indegree == 0 in unreached subgraph) and their children
        iq: Deque[int] = deque()
        for bid in sorted(unreached):
            if indegree[bid] == 0:
                definitely_lost.add(bid)
                iq.append(bid)

        while iq:
            u = iq.popleft()
            for v in sorted(unreached_edges.get(u, ())):
                if v not in definitely_lost and v not in indirectly_lost:
                    indirectly_lost.add(v)
                    parent_of[v] = u
                    iq.append(v)

        # Handle leaked cyclic structures (e.g. unreferenced circular linked list)
        remaining_cyclic = sorted(unreached - definitely_lost - indirectly_lost)
        for seed in remaining_cyclic:
            if seed in definitely_lost or seed in indirectly_lost:
                continue
            definitely_lost.add(seed)
            cq: Deque[int] = deque([seed])
            while cq:
                u = cq.popleft()
                for v in sorted(unreached_edges.get(u, ())):
                    if v not in definitely_lost and v not in indirectly_lost:
                        indirectly_lost.add(v)
                        parent_of[v] = u
                        cq.append(v)

        records: List[LeakRecord] = []
        diagnostics: List[Diagnostic] = []

        for bid in sorted(self._live_heap_blocks.keys()):
            blk = self._live_heap_blocks[bid]
            if bid in definitely_lost:
                cls = LeakClassification.DEFINITELY_LOST
                summary.definitely_lost_blocks += 1
                summary.definitely_lost_bytes += blk.size
            elif bid in indirectly_lost:
                cls = LeakClassification.INDIRECTLY_LOST
                summary.indirectly_lost_blocks += 1
                summary.indirectly_lost_bytes += blk.size
            elif bid in possibly_lost:
                cls = LeakClassification.POSSIBLY_LOST
                summary.possibly_lost_blocks += 1
                summary.possibly_lost_bytes += blk.size
            else:
                cls = LeakClassification.STILL_REACHABLE
                summary.still_reachable_blocks += 1
                summary.still_reachable_bytes += blk.size

            rec = LeakRecord(
                classification=cls,
                block_id=bid,
                size_bytes=blk.size,
                base_addr=blk.base_addr,
                alloc_thread=blk.alloc_thread,
                alloc_func=blk.alloc_func,
                alloc_span=blk.alloc_span,
                alloc_call_stack=blk.alloc_call_stack,
                referenced_by_block_id=parent_of.get(bid),
                via_interior_pointer=(cls == LeakClassification.POSSIBLY_LOST),
            )
            records.append(rec)

            if cls in (
                LeakClassification.DEFINITELY_LOST,
                LeakClassification.INDIRECTLY_LOST,
                LeakClassification.POSSIBLY_LOST,
            ):
                diagnostics.append(self._make_leak_diagnostic(rec, blk))

        summary.leak_records = records
        return HeapLeakReport(summary=summary, records=records, diagnostics=diagnostics)

    @staticmethod
    def _make_leak_diagnostic(rec: LeakRecord, blk: MemoryBlock) -> Diagnostic:
        stack_str = rec.format_call_stack()
        if rec.classification == LeakClassification.DEFINITELY_LOST:
            category = BugCategory.MEMORY_LEAK
            severity = BugSeverity.HIGH
            confidence = Confidence.CONFIRMED
            msg = (
                f"Definitely lost {rec.size_bytes} bytes allocated in '{rec.alloc_func}' "
                f"(call stack: {stack_str})"
            )
            remediation = "Free the allocated block along every control-flow exit path before losing the last pointer."
        elif rec.classification == LeakClassification.INDIRECTLY_LOST:
            category = BugCategory.MEMORY_LEAK
            severity = BugSeverity.MEDIUM
            confidence = Confidence.CONFIRMED
            msg = (
                f"Indirectly lost {rec.size_bytes} bytes allocated in '{rec.alloc_func}' "
                f"(only reachable via leaked parent block #{rec.referenced_by_block_id}; "
                f"call stack: {stack_str})"
            )
            remediation = "Free nested heap pointers recursively before freeing or losing their parent structure."
        else:
            category = BugCategory.POTENTIAL_MEMORY_LEAK
            severity = BugSeverity.MEDIUM
            confidence = Confidence.MEDIUM
            msg = (
                f"Possibly lost {rec.size_bytes} bytes allocated in '{rec.alloc_func}' "
                f"(only an interior pointer into the block remains reachable; call stack: {stack_str})"
            )
            remediation = "Retain the original base pointer returned by malloc/calloc/realloc so free() can be called."

        alloc_steps = [
            WitnessStep(
                step_index=idx + 1,
                thread_id=rec.alloc_thread,
                function_name=frame.func_name,
                description=(
                    f"Heap allocation of {rec.size_bytes} bytes at 0x{rec.base_addr:x}"
                    if idx == len(rec.alloc_call_stack) - 1
                    else f"Call site in '{frame.func_name}'"
                ),
                span=frame.span,
            )
            for idx, frame in enumerate(rec.alloc_call_stack)
        ]
        if not alloc_steps:
            alloc_steps = [
                WitnessStep(
                    step_index=1,
                    thread_id=rec.alloc_thread,
                    function_name=rec.alloc_func,
                    description=f"Allocated {rec.size_bytes} bytes at 0x{rec.base_addr:x}",
                    span=rec.alloc_span,
                )
            ]

        return Diagnostic(
            category=category,
            severity=severity,
            confidence=confidence,
            engine=EngineSource.DYNAMIC_VM,
            message=msg,
            function_name=rec.alloc_func,
            span=rec.alloc_span,
            witness=alloc_steps,
            counterexample=Counterexample(leaked_bytes=rec.size_bytes),
            remediation=remediation,
            metadata={
                "leak_classification": rec.classification.value,
                "leaked_bytes": rec.size_bytes,
                "block_id": rec.block_id,
                "alloc_call_stack": [f.format_short() for f in rec.alloc_call_stack],
                "referenced_by_block_id": rec.referenced_by_block_id,
            },
        )
