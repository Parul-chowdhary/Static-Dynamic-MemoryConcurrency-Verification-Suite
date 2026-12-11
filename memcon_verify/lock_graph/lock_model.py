"""Canonical lock identity, thread contexts, edge metadata, and pointer-to-lock resolution.

This module provides the foundational domain model for the Lock-Graph & Static
Concurrency Analyzer:

- ``LockAcquisitionMode``: Exclusive (mutex/spinlock/wrlock) vs shared-read
  (rwlock rdlock) acquisition semantics and compatibility algebra.
- ``ThreadContext``: Spawn-site-aware thread execution contexts with multi-instance
  tracking for thread pools spawned inside loops.
- ``LockId``, ``CondVarId``, ``MemoryLocationId``: Canonical equivalence-class
  identifiers derived from SSA provenance, GEP field/index paths, and
  ``PointsToResult`` alias sets.
- ``LockEdgeContext``: Full contextual metadata attached to directed edges in
  ``LockGraph`` (thread context, call stack, source span, gate locks, mode,
  trylock flag, guard hint, and intra-thread program point).
- ``PointerTargetResolver``: Context-sensitive pointer and access-path resolver
  bridging SSA IR values, GEP chains, local pointer slots, function parameter
  bindings, and ``AndersenPointsToAnalyzer`` results.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ..core.source import SourceSpan
from ..core.types import (
    ArrayType,
    AtomicType,
    LockKind,
    LockType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    UnionType,
)
from ..frontend.ir import (
    IRConst,
    IRFunction,
    IRGlobalRef,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRValue,
)
from ..frontend.points_to_prepass import AbstractLocation, MemoryRegionKind, PointsToResult


class LockAcquisitionMode(str, Enum):
    """Synchronization acquisition mode for mutexes, spinlocks, and rwlocks."""

    EXCLUSIVE = "exclusive"
    SHARED_READ = "shared_read"

    def conflicts_with(self, other: LockAcquisitionMode) -> bool:
        """Return True iff two acquisitions cannot safely overlap concurrently."""
        return not (
            self == LockAcquisitionMode.SHARED_READ
            and other == LockAcquisitionMode.SHARED_READ
        )

    def join(self, other: LockAcquisitionMode) -> LockAcquisitionMode:
        """Lattice meet for must-held mode across converging control-flow paths."""
        if self == other:
            return self
        return LockAcquisitionMode.SHARED_READ


class TargetOriginKind(str, Enum):
    """Provenance category of a resolved memory/lock/condvar target."""

    GLOBAL = "global"
    HEAP_ALLOC = "alloc"
    STACK_ALLOC = "stack"
    PARAM = "param"
    POINTS_TO = "alias"
    UNKNOWN = "unknown"


@dataclass(frozen=True, order=True)
class AccessStep:
    """Single structural projection step (struct field or array index) along a path."""

    kind: str  # "field" | "const_idx" | "dyn_idx"
    value: str  # field name, integer literal as str, or SSA expression tag

    def format_suffix(self) -> str:
        if self.kind == "field":
            return f".{self.value}"
        if self.kind == "const_idx":
            return f"[{self.value}]"
        return "[*]"

    @property
    def is_wildcard(self) -> bool:
        return self.kind == "dyn_idx"


@dataclass(frozen=True, order=True)
class ProgramPoint:
    """Static program location inside a function CFG."""

    function_name: str
    block_label: str
    instr_index: int
    instr_id: int = 0

    def format_short(self) -> str:
        return f"{self.function_name}:{self.block_label}#{self.instr_index}"


@dataclass(frozen=True)
class ThreadContext:
    """Static representation of a thread execution context (main or spawned worker).

    Two threads running the same worker function are distinguished either by having
    distinct spawn sites (different ``thread_id`` values) or by ``is_multi_instance=True``
    when a single spawn site executes inside a loop or repeated helper call.
    """

    thread_id: str
    entry_function: str
    spawn_site_fn: Optional[str] = None
    spawn_block: Optional[str] = None
    spawn_instr_id: Optional[int] = None
    spawn_span: Optional[SourceSpan] = None
    parent_thread_id: Optional[str] = None
    spawn_call_stack: Tuple[str, ...] = ()
    root_spawn_point: Optional[ProgramPoint] = None
    thread_handle_id: Optional[str] = None
    is_detached: bool = False
    is_multi_instance: bool = False
    arg_target_keys: Tuple[str, ...] = ()

    @property
    def is_main(self) -> bool:
        return self.parent_thread_id is None and self.spawn_site_fn is None

    def format_label(self) -> str:
        suffix = "[multi]" if self.is_multi_instance else ""
        return f"{self.thread_id}({self.entry_function}){suffix}"

    def __str__(self) -> str:
        return self.thread_id


@dataclass(frozen=True)
class LockId:
    """Canonical lock equivalence-class identifier used as LockGraph node."""

    canonical_id: str
    kind: LockKind = LockKind.MUTEX
    display_name: str = ""
    root_kind: TargetOriginKind = TargetOriginKind.UNKNOWN
    base_name: str = ""
    field_path: Tuple[str, ...] = ()
    element_index: Optional[int] = None
    abstract_locations: FrozenSet[AbstractLocation] = frozenset()
    is_singleton: bool = True
    is_thread_private: bool = False
    base_object_id: str = ""
    ssa_expr_tag: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.display_name:
            object.__setattr__(self, "display_name", self.canonical_id)
        if not self.base_object_id:
            object.__setattr__(self, "base_object_id", self.base_name or self.canonical_id)

    @property
    def is_recursive(self) -> bool:
        return self.kind == LockKind.RECURSIVE_MUTEX

    @property
    def is_rwlock(self) -> bool:
        return self.kind == LockKind.RWLOCK

    @property
    def is_spinlock(self) -> bool:
        return self.kind == LockKind.SPINLOCK

    def same_runtime_instance_for_self_lock(self, other: LockId) -> bool:
        """Return True when two acquisitions unambiguously refer to the same lock instance.

        Non-singleton summary locks (such as ``forks[i]`` vs ``forks[j]``) only represent
        the same runtime instance if they share an identical SSA index expression tag
        within the same function context.
        """
        if self.canonical_id != other.canonical_id:
            return False
        if self.is_singleton and other.is_singleton:
            return True
        if self.ssa_expr_tag and other.ssa_expr_tag:
            return self.ssa_expr_tag == other.ssa_expr_tag
        return False

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, LockId):
            return NotImplemented
        return self.canonical_id < other.canonical_id

    def __str__(self) -> str:
        return self.canonical_id


@dataclass(frozen=True)
class CondVarId:
    """Canonical condition-variable identifier."""

    canonical_id: str
    display_name: str
    root_kind: TargetOriginKind = TargetOriginKind.UNKNOWN
    base_object_id: str = ""
    abstract_locations: FrozenSet[AbstractLocation] = frozenset()
    is_singleton: bool = True

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, CondVarId):
            return NotImplemented
        return self.canonical_id < other.canonical_id

    def __str__(self) -> str:
        return self.canonical_id


@dataclass(frozen=True)
class MemoryLocationId:
    """Canonical shared-memory object or sub-field identifier for race/atomicity checks."""

    canonical_id: str
    root_kind: TargetOriginKind
    base_object_id: str
    access_path: Tuple[AccessStep, ...] = ()
    abstract_locations: FrozenSet[AbstractLocation] = frozenset()
    is_singleton: bool = True
    is_const: bool = False
    is_atomic_type: bool = False
    is_sync_object: bool = False
    alloc_function: str = ""
    is_escaped: bool = False
    ssa_expr_tag: str = ""

    def may_alias(self, other: MemoryLocationId) -> bool:
        """Field- and index-sensitive static aliasing predicate."""
        if self.canonical_id == other.canonical_id:
            return True
        if self.base_object_id != other.base_object_id:
            if self.abstract_locations and other.abstract_locations:
                if not (self.abstract_locations & other.abstract_locations):
                    return False
            else:
                return False
        # Same base object: compare field/index access paths pairwise
        min_len = min(len(self.access_path), len(other.access_path))
        for idx in range(min_len):
            s1 = self.access_path[idx]
            s2 = other.access_path[idx]
            if s1.kind == "field" and s2.kind == "field":
                if s1.value != s2.value:
                    return False
            elif s1.kind == "const_idx" and s2.kind == "const_idx":
                if s1.value != s2.value:
                    return False
            elif s1.kind != s2.kind:
                if not (s1.is_wildcard or s2.is_wildcard):
                    return False
        # Whole-struct access (shorter path) aliases any sub-field of the same base
        return True

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, MemoryLocationId):
            return NotImplemented
        return self.canonical_id < other.canonical_id

    def __str__(self) -> str:
        return self.canonical_id


@dataclass(frozen=True)
class LockEdgeContext:
    """Contextual edge annotation for a lock-order transition ``src -> dst``."""

    thread_ctx: ThreadContext
    source_span: Optional[SourceSpan] = None
    call_stack: Tuple[str, ...] = ()
    gate_locks: FrozenSet[LockId] = frozenset()
    mode: LockAcquisitionMode = LockAcquisitionMode.EXCLUSIVE
    held_mode: LockAcquisitionMode = LockAcquisitionMode.EXCLUSIVE
    is_trylock: bool = False
    guard_hint: str = "unconditional"
    held_span: Optional[SourceSpan] = None
    held_point: Optional[ProgramPoint] = None
    acquire_point: Optional[ProgramPoint] = None
    root_point: Optional[ProgramPoint] = None

    def format_short(self) -> str:
        stack = "->".join(self.call_stack) if self.call_stack else self.thread_ctx.entry_function
        loc = self.source_span.format_short() if self.source_span else "<no-span>"
        gates = ",".join(sorted(g.canonical_id for g in self.gate_locks))
        gate_str = f" gates=[{gates}]" if gates else ""
        return f"[{self.thread_ctx.thread_id} @ {stack} ({loc}) {self.held_mode.value}->{self.mode.value}{gate_str}]"


@dataclass(frozen=True)
class SymbolicTarget:
    """Context-independent symbolic pointer target resolved from SSA IR.

    During bottom-up interprocedural summarization, targets may remain relative to
    function formal parameters (``TargetOriginKind.PARAM``). At call sites and
    thread spawn sites, ``substitute_params`` binds formal parameter roots to
    the caller's actual argument targets while preserving GEP access paths.
    """

    origin_kind: TargetOriginKind
    base_id: str
    function_name: str = ""
    param_index: Optional[int] = None
    param_name: str = ""
    alloc_instr_id: Optional[int] = None
    access_path: Tuple[AccessStep, ...] = ()
    lock_kind: Optional[LockKind] = None
    is_summary: bool = False
    is_const: bool = False
    is_atomic_type: bool = False
    is_sync_object: bool = False
    abstract_locations: FrozenSet[AbstractLocation] = frozenset()
    ssa_expr_tag: str = ""

    def append_steps(self, steps: Tuple[AccessStep, ...], refined_lock_kind: Optional[LockKind] = None) -> SymbolicTarget:
        """Append structural GEP access steps, coalescing consecutive constant indices."""
        if not steps:
            if refined_lock_kind is not None and refined_lock_kind != self.lock_kind:
                return SymbolicTarget(
                    origin_kind=self.origin_kind,
                    base_id=self.base_id,
                    function_name=self.function_name,
                    param_index=self.param_index,
                    param_name=self.param_name,
                    alloc_instr_id=self.alloc_instr_id,
                    access_path=self.access_path,
                    lock_kind=refined_lock_kind,
                    is_summary=self.is_summary,
                    is_const=self.is_const,
                    is_atomic_type=self.is_atomic_type,
                    is_sync_object=self.is_sync_object,
                    abstract_locations=self.abstract_locations,
                    ssa_expr_tag=self.ssa_expr_tag,
                )
            return self

        merged = list(self.access_path)
        for st in steps:
            if (
                merged
                and merged[-1].kind == "const_idx"
                and st.kind == "const_idx"
            ):
                total = int(merged[-1].value) + int(st.value)
                merged[-1] = AccessStep("const_idx", str(total))
            elif (
                merged
                and merged[-1].kind == "const_idx"
                and st.kind == "dyn_idx"
            ):
                merged[-1] = st
            else:
                merged.append(st)

        # Propagate field path onto AbstractLocations when available
        new_locs: Set[AbstractLocation] = set()
        for loc in self.abstract_locations:
            cur = loc
            for st in steps:
                if st.kind == "field":
                    cur = cur.with_field(st.value)
            new_locs.add(cur)

        any_wildcard = any(st.is_wildcard for st in merged)
        return SymbolicTarget(
            origin_kind=self.origin_kind,
            base_id=self.base_id,
            function_name=self.function_name,
            param_index=self.param_index,
            param_name=self.param_name,
            alloc_instr_id=self.alloc_instr_id,
            access_path=tuple(merged),
            lock_kind=refined_lock_kind if refined_lock_kind is not None else self.lock_kind,
            is_summary=self.is_summary or any_wildcard,
            is_const=self.is_const,
            is_atomic_type=self.is_atomic_type,
            is_sync_object=self.is_sync_object,
            abstract_locations=frozenset(new_locs) if new_locs else self.abstract_locations,
            ssa_expr_tag=self.ssa_expr_tag,
        )

    def with_ssa_tag(self, tag: str) -> SymbolicTarget:
        if tag == self.ssa_expr_tag:
            return self
        return SymbolicTarget(
            origin_kind=self.origin_kind,
            base_id=self.base_id,
            function_name=self.function_name,
            param_index=self.param_index,
            param_name=self.param_name,
            alloc_instr_id=self.alloc_instr_id,
            access_path=self.access_path,
            lock_kind=self.lock_kind,
            is_summary=self.is_summary,
            is_const=self.is_const,
            is_atomic_type=self.is_atomic_type,
            is_sync_object=self.is_sync_object,
            abstract_locations=self.abstract_locations,
            ssa_expr_tag=tag,
        )

    def substitute_params(
        self,
        callee_name: str,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> Tuple[SymbolicTarget, ...]:
        """Bind formal parameter targets of ``callee_name`` to caller actual targets."""
        if (
            self.origin_kind == TargetOriginKind.PARAM
            and self.function_name == callee_name
            and self.param_index is not None
            and self.param_index in bindings
        ):
            bound: List[SymbolicTarget] = []
            for actual in bindings[self.param_index]:
                inst = actual.append_steps(self.access_path, refined_lock_kind=self.lock_kind)
                if self.ssa_expr_tag and not inst.ssa_expr_tag:
                    inst = inst.with_ssa_tag(self.ssa_expr_tag)
                bound.append(inst)
            return tuple(bound) if bound else (self,)
        return (self,)

    def base_object_key(self) -> str:
        if self.origin_kind == TargetOriginKind.GLOBAL:
            return f"global:{self.base_id}"
        if self.origin_kind == TargetOriginKind.HEAP_ALLOC:
            return f"alloc#{self.base_id}"
        if self.origin_kind == TargetOriginKind.STACK_ALLOC:
            return f"stack#{self.base_id}"
        if self.origin_kind == TargetOriginKind.PARAM:
            return f"param#{self.function_name}.{self.param_name}"
        return self.base_id

    def format_canonical(self, include_fn_in_param: bool = False) -> str:
        path_str = "".join(st.format_suffix() for st in self.access_path)
        if self.origin_kind == TargetOriginKind.GLOBAL:
            return f"global:&{self.base_id}{path_str}"
        if self.origin_kind == TargetOriginKind.HEAP_ALLOC:
            return f"alloc#{self.base_id}{path_str}"
        if self.origin_kind == TargetOriginKind.STACK_ALLOC:
            return f"stack#{self.base_id}{path_str}"
        if self.origin_kind == TargetOriginKind.PARAM:
            idx_part = f"arg{self.param_index}" if self.param_index is not None else self.param_name
            head = (
                f"param#{self.function_name}.{idx_part}"
                if include_fn_in_param
                else f"param#{idx_part}"
            )
            if path_str.startswith("."):
                return f"{head}->{path_str[1:]}"
            return f"{head}{path_str}"
        if self.origin_kind == TargetOriginKind.POINTS_TO:
            return f"{self.base_id}{path_str}"
        return f"unknown:{self.base_id}{path_str}"

    @property
    def is_singleton(self) -> bool:
        if self.is_summary:
            return False
        if self.origin_kind in (TargetOriginKind.PARAM, TargetOriginKind.UNKNOWN):
            return False
        if any(st.is_wildcard for st in self.access_path):
            return False
        if len(self.abstract_locations) > 1:
            return False
        return all(not loc.is_summary for loc in self.abstract_locations)


def _unwrap_pointer_or_array(t: Optional[Type]) -> Optional[Type]:
    cur = t
    depth = 0
    while cur is not None and depth < 8:
        if isinstance(cur, PointerType):
            cur = cur.pointee
        elif isinstance(cur, ArrayType):
            cur = cur.element
        else:
            break
        depth += 1
    return cur


def _extract_lock_kind(t: Optional[Type], default_kind: Optional[LockKind] = None) -> Optional[LockKind]:
    if t is None:
        return default_kind
    if isinstance(t, LockType):
        return t.lock_kind
    inner = _unwrap_pointer_or_array(t)
    if isinstance(inner, LockType):
        return inner.lock_kind
    return default_kind


def _extract_atomic_flag(t: Optional[Type]) -> bool:
    if t is None:
        return False
    if isinstance(t, AtomicType):
        return True
    inner = _unwrap_pointer_or_array(t)
    return isinstance(inner, AtomicType)


def _extract_sync_flag(t: Optional[Type]) -> bool:
    if t is None:
        return False
    if t.is_sync_object():
        return True
    inner = _unwrap_pointer_or_array(t)
    return inner.is_sync_object() if inner is not None else False


class LockEquivalenceRegistry:
    """Maintains union-find alias equivalence classes and canonical IDs for locks/mem/condvars."""

    def __init__(self, points_to: PointsToResult) -> None:
        self.points_to = points_to
        self._parent: Dict[str, str] = {}
        self._lock_cache: Dict[Tuple[str, Optional[LockKind], str], LockId] = {}

    def find(self, key: str) -> str:
        if key not in self._parent:
            self._parent[key] = key
            return key
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        cur = key
        while cur != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: str, b: str) -> str:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        # Prefer deterministic lexicographically smaller global/alloc representative
        if self._priority(rb) < self._priority(ra):
            ra, rb = rb, ra
        self._parent[rb] = ra
        return ra

    @staticmethod
    def _priority(key: str) -> Tuple[int, str]:
        if key.startswith("global:"):
            return (0, key)
        if key.startswith("alloc#"):
            return (1, key)
        if key.startswith("stack#"):
            return (2, key)
        if key.startswith("param#"):
            return (3, key)
        return (4, key)

    def to_lock_id(
        self,
        target: SymbolicTarget,
        fallback_kind: LockKind = LockKind.MUTEX,
        include_fn_in_param: bool = True,
        thread_private_allocs: Optional[FrozenSet[str]] = None,
    ) -> LockId:
        """Convert a ``SymbolicTarget`` into a canonical ``LockId``."""
        raw_id = target.format_canonical(include_fn_in_param=include_fn_in_param)
        canon = self.find(raw_id)
        kind = target.lock_kind or fallback_kind
        cache_key = (canon, kind)
        cached = self._lock_cache.get(cache_key)
        if cached is not None:
            return cached

        field_path = tuple(st.value for st in target.access_path if st.kind == "field")
        const_indices = [int(st.value) for st in target.access_path if st.kind == "const_idx"]
        elem_idx = const_indices[-1] if const_indices else None
        base_obj = target.base_object_key()
        is_priv = False
        if thread_private_allocs and base_obj in thread_private_allocs:
            is_priv = True
        elif target.origin_kind == TargetOriginKind.STACK_ALLOC:
            if not any(loc in self.points_to.escaped_locations for loc in target.abstract_locations):
                is_priv = True

        lock_id = LockId(
            canonical_id=canon,
            kind=kind,
            display_name=canon,
            root_kind=target.origin_kind,
            base_name=target.base_id,
            field_path=field_path,
            element_index=elem_idx,
            abstract_locations=target.abstract_locations,
            is_singleton=target.is_singleton,
            is_thread_private=is_priv,
            base_object_id=base_obj,
            ssa_expr_tag=target.ssa_expr_tag,
        )
        self._lock_cache[cache_key] = lock_id
        return lock_id

    def to_condvar_id(self, target: SymbolicTarget) -> CondVarId:
        canon = self.find(target.format_canonical(include_fn_in_param=True))
        return CondVarId(
            canonical_id=canon,
            display_name=canon,
            root_kind=target.origin_kind,
            base_object_id=target.base_object_key(),
            abstract_locations=target.abstract_locations,
            is_singleton=target.is_singleton,
        )

    def to_memory_id(self, target: SymbolicTarget) -> MemoryLocationId:
        canon = target.format_canonical(include_fn_in_param=True)
        escaped = False
        if target.origin_kind == TargetOriginKind.GLOBAL:
            escaped = True
        elif any(loc in self.points_to.escaped_locations for loc in target.abstract_locations):
            escaped = True
        elif any(loc in self.points_to.thread_shared_locations for loc in target.abstract_locations):
            escaped = True
        return MemoryLocationId(
            canonical_id=canon,
            root_kind=target.origin_kind,
            base_object_id=target.base_object_key(),
            access_path=target.access_path,
            abstract_locations=target.abstract_locations,
            is_singleton=target.is_singleton,
            is_const=target.is_const,
            is_atomic_type=target.is_atomic_type,
            is_sync_object=target.is_sync_object,
            alloc_function=target.function_name,
            is_escaped=escaped,
            ssa_expr_tag=target.ssa_expr_tag,
        )


@dataclass(frozen=True)
class TrylockPolarity:
    """Tracks whether an SSA boolean/integer register corresponds to trylock success."""

    lock_targets: Tuple[SymbolicTarget, ...]
    mode: LockAcquisitionMode
    succeeds_when_true: bool
    trylock_span: Optional[SourceSpan] = None
    trylock_instr_id: int = 0

    def invert(self) -> TrylockPolarity:
        return TrylockPolarity(
            lock_targets=self.lock_targets,
            mode=self.mode,
            succeeds_when_true=not self.succeeds_when_true,
            trylock_span=self.trylock_span,
            trylock_instr_id=self.trylock_instr_id,
        )


class PointerTargetResolver:
    """Resolves IRValues in any function to symbolic targets using SSA + PointsTo."""

    def __init__(self, module: IRModule, points_to: PointsToResult) -> None:
        self.module = module
        self.points_to = points_to
        self._fn_defs: Dict[str, Dict[IRRegister, Tuple[str, IRInstruction]]] = {}
        self._local_slot_stores: Dict[str, Dict[IRRegister, List[IRValue]]] = {}
        self._param_index_map: Dict[str, Dict[IRRegister, int]] = {}
        self._callee_return_targets: Dict[str, Tuple[SymbolicTarget, ...]] = {}
        self._build_indices()

    def _build_indices(self) -> None:
        for fn in self.module.defined_functions():
            self._fn_defs[fn.name] = fn.def_map()
            self._param_index_map[fn.name] = {
                p.register: idx for idx, p in enumerate(fn.parameters)
            }
            slot_stores: Dict[IRRegister, List[IRValue]] = {}
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.STORE and len(ins.operands) >= 2:
                    dst = ins.operands[1]
                    if isinstance(dst, IRRegister):
                        slot_stores.setdefault(dst, []).append(ins.operands[0])
            self._local_slot_stores[fn.name] = slot_stores

    def resolve(
        self,
        fn_name: str,
        val: IRValue,
        default_lock_kind: Optional[LockKind] = None,
        _visited: Optional[Set[Tuple[str, str]]] = None,
    ) -> Tuple[SymbolicTarget, ...]:
        """Resolve an SSA value inside ``fn_name`` to one or more ``SymbolicTarget``s."""
        if _visited is None:
            _visited = set()

        if isinstance(val, IRGlobalRef):
            gvar = self.module.globals.get(val.name)
            gtype = gvar.value_type if gvar is not None else val.ir_type
            lkind = _extract_lock_kind(gtype, default_lock_kind)
            loc = self.points_to.all_locations.get(f"global:{val.name}")
            locs = frozenset({loc} if loc is not None else ())
            return (
                SymbolicTarget(
                    origin_kind=TargetOriginKind.GLOBAL,
                    base_id=val.name,
                    function_name="<global>",
                    lock_kind=lkind,
                    is_const=bool(gvar.is_const) if gvar else False,
                    is_atomic_type=_extract_atomic_flag(gtype),
                    is_sync_object=_extract_sync_flag(gtype),
                    abstract_locations=locs,
                ),
            )

        if not isinstance(val, IRRegister):
            return ()

        visit_key = (fn_name, val.full_name)
        if visit_key in _visited:
            return ()
        _visited = _visited | {visit_key}

        # Check function parameters
        param_idx = self._param_index_map.get(fn_name, {}).get(val)
        if param_idx is not None:
            fn = self.module.get_function(fn_name)
            pname = fn.parameters[param_idx].name if fn is not None else val.name
            lkind = _extract_lock_kind(val.ir_type, default_lock_kind)
            ploc = self.points_to.all_locations.get(f"param:{fn_name}.{pname}")
            locs = frozenset({ploc} if ploc is not None else ())
            return (
                SymbolicTarget(
                    origin_kind=TargetOriginKind.PARAM,
                    base_id=f"{fn_name}.{pname}",
                    function_name=fn_name,
                    param_index=param_idx,
                    param_name=pname,
                    lock_kind=lkind,
                    is_atomic_type=_extract_atomic_flag(val.ir_type),
                    is_sync_object=_extract_sync_flag(val.ir_type),
                    abstract_locations=locs,
                ),
            )

        def_entry = self._fn_defs.get(fn_name, {}).get(val)
        if def_entry is None:
            return self._fallback_from_points_to(fn_name, val, default_lock_kind)

        blk_lbl, ins = def_entry
        fn = self.module.get_function(fn_name)

        if ins.opcode == IROpcode.ALLOCA:
            alloc_t = ins.target_type or val.ir_type
            lkind = _extract_lock_kind(alloc_t, default_lock_kind)
            loc = self.points_to.all_locations.get(f"stack:{fn_name}.{val.name}")
            locs = frozenset({loc} if loc is not None else ())
            return (
                SymbolicTarget(
                    origin_kind=TargetOriginKind.STACK_ALLOC,
                    base_id=f"{fn_name}.{val.name}",
                    function_name=fn_name,
                    alloc_instr_id=ins.instr_id,
                    lock_kind=lkind,
                    is_atomic_type=_extract_atomic_flag(alloc_t),
                    is_sync_object=_extract_sync_flag(alloc_t),
                    abstract_locations=locs,
                ),
            )

        if ins.opcode in (IROpcode.MALLOC, IROpcode.CALLOC):
            is_sum = fn is not None and blk_lbl != fn.entry_block
            loc = self.points_to.all_locations.get(f"heap:{fn_name}#{ins.instr_id}")
            locs = frozenset({loc} if loc is not None else ())
            lkind = _extract_lock_kind(val.ir_type, default_lock_kind)
            return (
                SymbolicTarget(
                    origin_kind=TargetOriginKind.HEAP_ALLOC,
                    base_id=f"{fn_name}#{ins.instr_id}",
                    function_name=fn_name,
                    alloc_instr_id=ins.instr_id,
                    lock_kind=lkind,
                    is_summary=is_sum,
                    is_atomic_type=_extract_atomic_flag(val.ir_type),
                    is_sync_object=_extract_sync_flag(val.ir_type),
                    abstract_locations=locs,
                ),
            )

        if ins.opcode == IROpcode.REALLOC:
            base = (
                self.resolve(fn_name, ins.operands[0], default_lock_kind, _visited)
                if ins.operands
                else ()
            )
            loc = self.points_to.all_locations.get(f"heap:{fn_name}#{ins.instr_id}")
            locs = frozenset({loc} if loc is not None else ())
            extra = SymbolicTarget(
                origin_kind=TargetOriginKind.HEAP_ALLOC,
                base_id=f"{fn_name}#{ins.instr_id}",
                function_name=fn_name,
                alloc_instr_id=ins.instr_id,
                lock_kind=_extract_lock_kind(val.ir_type, default_lock_kind),
                is_summary=True,
                abstract_locations=locs,
            )
            return self._dedup_targets((*base, extra))

        if ins.opcode in (IROpcode.COPY, IROpcode.CAST) and ins.operands:
            refined = _extract_lock_kind(ins.target_type or val.ir_type, default_lock_kind)
            inner = self.resolve(fn_name, ins.operands[0], refined, _visited)
            if not inner:
                return ()
            out: List[SymbolicTarget] = []
            for tgt in inner:
                lkind = tgt.lock_kind or refined
                if lkind != tgt.lock_kind:
                    out.append(tgt.append_steps((), refined_lock_kind=lkind))
                else:
                    out.append(tgt)
            return self._dedup_targets(out)

        if ins.opcode == IROpcode.GEP and ins.operands:
            base_targets = self.resolve(fn_name, ins.operands[0], None, _visited)
            steps = self._gep_steps(fn_name, ins)
            gep_lkind = _extract_lock_kind(val.ir_type, default_lock_kind)
            gep_atomic = _extract_atomic_flag(val.ir_type)
            gep_sync = _extract_sync_flag(val.ir_type)
            out_gep: List[SymbolicTarget] = []
            for bt in base_targets:
                nt = bt.append_steps(steps, refined_lock_kind=gep_lkind)
                if (gep_atomic and not nt.is_atomic_type) or (gep_sync and not nt.is_sync_object):
                    nt = replace(
                        nt,
                        is_atomic_type=nt.is_atomic_type or gep_atomic,
                        is_sync_object=nt.is_sync_object or gep_sync,
                    )
                if any(s.is_wildcard for s in steps):
                    tag = f"{fn_name}:{self._expr_signature(fn_name, ins.operands[1])}" if len(ins.operands) > 1 else ""
                    if tag:
                        nt = nt.with_ssa_tag(tag)
                out_gep.append(nt)
            return self._dedup_targets(out_gep)

        if ins.opcode == IROpcode.PHI:
            phi_res: List[SymbolicTarget] = []
            for _, inc_val in ins.phi_incoming:
                phi_res.extend(self.resolve(fn_name, inc_val, default_lock_kind, _visited))
            return self._dedup_targets(phi_res)

        if ins.opcode == IROpcode.SELECT and len(ins.operands) >= 3:
            sel_res: List[SymbolicTarget] = []
            for op in ins.operands[1:3]:
                sel_res.extend(self.resolve(fn_name, op, default_lock_kind, _visited))
            return self._dedup_targets(sel_res)

        if ins.opcode == IROpcode.LOAD and ins.operands:
            ptr_op = ins.operands[0]
            # Check local non-escaped alloca stores first (e.g. `pthread_mutex_t* p = &g_mu;`)
            if isinstance(ptr_op, IRRegister):
                stored_vals = self._local_slot_stores.get(fn_name, {}).get(ptr_op, [])
                if stored_vals:
                    local_res: List[SymbolicTarget] = []
                    for sv in stored_vals:
                        local_res.extend(self.resolve(fn_name, sv, default_lock_kind, _visited))
                    if local_res:
                        return self._dedup_targets(local_res)
            # Fall back to PointsToResult memory graph + val points-to
            return self._fallback_from_points_to(fn_name, val, default_lock_kind)

        if ins.opcode == IROpcode.CALL and ins.callee_name:
            callee = self.module.get_function(ins.callee_name)
            if callee is not None and not callee.is_declaration:
                ret_targets = self._get_callee_return_targets(callee, _visited)
                if ret_targets:
                    bindings: Dict[int, Tuple[SymbolicTarget, ...]] = {}
                    for idx, arg in enumerate(ins.operands):
                        bindings[idx] = self.resolve(fn_name, arg, None, _visited)
                    bound_res: List[SymbolicTarget] = []
                    for rt in ret_targets:
                        bound_res.extend(rt.substitute_params(callee.name, bindings))
                    if bound_res:
                        return self._dedup_targets(bound_res)

        return self._fallback_from_points_to(fn_name, val, default_lock_kind)

    def resolve_thread_handle(self, fn_name: str, handle_val: IRValue) -> Optional[str]:
        """Resolve a ``pthread_t`` value (at join/detach) or ``pthread_t*`` (at spawn) to a handle ID."""
        if isinstance(handle_val, IRRegister):
            def_entry = self._fn_defs.get(fn_name, {}).get(handle_val)
            if def_entry is not None and def_entry[1].opcode == IROpcode.LOAD and def_entry[1].operands:
                handle_val = def_entry[1].operands[0]
        targets = self.resolve(fn_name, handle_val)
        if not targets:
            return None
        # Normalize array element vs decayed handle pointer
        ids = sorted({t.format_canonical(include_fn_in_param=True) for t in targets})
        return "|".join(ids)

    def _get_callee_return_targets(
        self,
        callee: IRFunction,
        _visited: Set[Tuple[str, str]],
    ) -> Tuple[SymbolicTarget, ...]:
        if callee.name in self._callee_return_targets:
            return self._callee_return_targets[callee.name]
        self._callee_return_targets[callee.name] = ()
        found: List[SymbolicTarget] = []
        for _, ins in callee.all_instructions():
            if ins.opcode == IROpcode.RET and ins.operands:
                found.extend(self.resolve(callee.name, ins.operands[0], None, _visited))
        res = self._dedup_targets(found)
        self._callee_return_targets[callee.name] = res
        return res

    def _gep_steps(self, fn_name: str, ins: IRInstruction) -> Tuple[AccessStep, ...]:
        if ins.field_name:
            return (AccessStep("field", ins.field_name),)
        if len(ins.operands) >= 2:
            idx_op = ins.operands[1]
            const_val = self._eval_const_int(fn_name, idx_op)
            if const_val is not None:
                return (AccessStep("const_idx", str(const_val)),)
            sig = self._expr_signature(fn_name, idx_op)
            return (AccessStep("dyn_idx", sig),)
        return ()

    def _eval_const_int(self, fn_name: str, val: IRValue) -> Optional[int]:
        if isinstance(val, IRConst) and isinstance(val.value, int) and not isinstance(val.value, bool):
            return val.value
        if isinstance(val, IRRegister):
            def_entry = self._fn_defs.get(fn_name, {}).get(val)
            if def_entry is not None:
                _, ins = def_entry
                if ins.opcode in (IROpcode.COPY, IROpcode.CAST) and ins.operands:
                    return self._eval_const_int(fn_name, ins.operands[0])
        return None

    def _expr_signature(self, fn_name: str, val: IRValue, depth: int = 0) -> str:
        if depth > 4:
            return "*"
        if isinstance(val, IRConst):
            return str(val.value)
        if isinstance(val, IRGlobalRef):
            return f"@{val.name}"
        if isinstance(val, IRRegister):
            def_entry = self._fn_defs.get(fn_name, {}).get(val)
            if def_entry is not None:
                _, ins = def_entry
                if ins.opcode in (IROpcode.COPY, IROpcode.CAST) and ins.operands:
                    return self._expr_signature(fn_name, ins.operands[0], depth + 1)
                if ins.opcode in (IROpcode.ADD, IROpcode.SUB, IROpcode.SREM, IROpcode.UREM) and len(ins.operands) >= 2:
                    l = self._expr_signature(fn_name, ins.operands[0], depth + 1)
                    r = self._expr_signature(fn_name, ins.operands[1], depth + 1)
                    return f"({ins.opcode.value} {l} {r})"
            return val.full_name
        return "?"

    def _fallback_from_points_to(
        self,
        fn_name: str,
        val: IRRegister,
        default_lock_kind: Optional[LockKind],
    ) -> Tuple[SymbolicTarget, ...]:
        pts = self.points_to.points_to_reg(fn_name, val)
        if not pts:
            return (
                SymbolicTarget(
                    origin_kind=TargetOriginKind.UNKNOWN,
                    base_id=f"{fn_name}.{val.full_name}",
                    function_name=fn_name,
                    lock_kind=_extract_lock_kind(val.ir_type, default_lock_kind),
                    is_summary=True,
                ),
            )
        # Prefer concrete (non-param-external) locations when available
        concrete = {loc for loc in pts if loc.kind != MemoryRegionKind.PARAM_EXTERNAL}
        chosen = concrete if concrete else pts
        lkind = _extract_lock_kind(val.ir_type, default_lock_kind)
        targets: List[SymbolicTarget] = []
        for loc in sorted(chosen, key=lambda x: str(x)):
            targets.append(self._target_from_abstract_loc(loc, lkind, val.ir_type))
        return self._dedup_targets(targets)

    def _target_from_abstract_loc(
        self,
        loc: AbstractLocation,
        lock_kind: Optional[LockKind],
        ir_type: Type,
    ) -> SymbolicTarget:
        steps = tuple(AccessStep("field", fp) for fp in loc.field_path)
        if loc.kind == MemoryRegionKind.GLOBAL_VAR:
            gname = loc.loc_id.removeprefix("global:")
            gvar = self.module.globals.get(gname)
            return SymbolicTarget(
                origin_kind=TargetOriginKind.GLOBAL,
                base_id=gname,
                function_name="<global>",
                access_path=steps,
                lock_kind=lock_kind,
                is_summary=loc.is_summary,
                is_const=bool(gvar.is_const) if gvar else False,
                is_atomic_type=_extract_atomic_flag(ir_type),
                is_sync_object=_extract_sync_flag(ir_type),
                abstract_locations=frozenset({loc}),
            )
        if loc.kind == MemoryRegionKind.HEAP_ALLOC:
            hid = loc.loc_id.removeprefix("heap:")
            return SymbolicTarget(
                origin_kind=TargetOriginKind.HEAP_ALLOC,
                base_id=hid,
                function_name=loc.function_name,
                access_path=steps,
                lock_kind=lock_kind,
                is_summary=loc.is_summary,
                is_atomic_type=_extract_atomic_flag(ir_type),
                is_sync_object=_extract_sync_flag(ir_type),
                abstract_locations=frozenset({loc}),
            )
        if loc.kind == MemoryRegionKind.STACK_ALLOCA:
            sid = loc.loc_id.removeprefix("stack:")
            return SymbolicTarget(
                origin_kind=TargetOriginKind.STACK_ALLOC,
                base_id=sid,
                function_name=loc.function_name,
                access_path=steps,
                lock_kind=lock_kind,
                is_summary=loc.is_summary,
                is_atomic_type=_extract_atomic_flag(ir_type),
                is_sync_object=_extract_sync_flag(ir_type),
                abstract_locations=frozenset({loc}),
            )
        if loc.kind == MemoryRegionKind.PARAM_EXTERNAL:
            pid = loc.loc_id.removeprefix("param:")
            fn_name, _, pname = pid.partition(".")
            fn = self.module.get_function(fn_name)
            p_idx: Optional[int] = None
            if fn is not None:
                for i, p in enumerate(fn.parameters):
                    if p.name == pname:
                        p_idx = i
                        break
            return SymbolicTarget(
                origin_kind=TargetOriginKind.PARAM,
                base_id=pid,
                function_name=fn_name,
                param_index=p_idx,
                param_name=pname,
                access_path=steps,
                lock_kind=lock_kind,
                is_summary=True,
                is_atomic_type=_extract_atomic_flag(ir_type),
                is_sync_object=_extract_sync_flag(ir_type),
                abstract_locations=frozenset({loc}),
            )
        return SymbolicTarget(
            origin_kind=TargetOriginKind.POINTS_TO,
            base_id=loc.loc_id,
            function_name=loc.function_name,
            access_path=steps,
            lock_kind=lock_kind,
            is_summary=loc.is_summary,
            is_atomic_type=_extract_atomic_flag(ir_type),
            is_sync_object=_extract_sync_flag(ir_type),
            abstract_locations=frozenset({loc}),
        )

    @staticmethod
    def _dedup_targets(targets: Iterable[SymbolicTarget]) -> Tuple[SymbolicTarget, ...]:
        seen: Dict[Tuple[str, Optional[LockKind], str], SymbolicTarget] = {}
        for t in targets:
            key = (t.format_canonical(include_fn_in_param=True), t.lock_kind, t.ssa_expr_tag)
            if key not in seen:
                seen[key] = t
        return tuple(seen.values())


def resolve_trylock_condition(
    fn: IRFunction,
    cond_val: IRValue,
    trylock_regs: Dict[IRRegister, TrylockPolarity],
    def_map: Dict[IRRegister, Tuple[str, IRInstruction]],
    _depth: int = 0,
) -> Optional[TrylockPolarity]:
    """Trace an SSA condition expression back to a ``MUTEX_TRYLOCK`` / ``RWLOCK_TRY*`` result.

    Handles standard C idioms produced by ``IRBuilder``:
    - ``if (pthread_mutex_trylock(&m) == 0)`` -> ``succeeds_when_true=True``
    - ``if (!pthread_mutex_trylock(&m))`` -> ``succeeds_when_true=True``
    - ``if (pthread_mutex_trylock(&m) != 0)`` -> ``succeeds_when_true=False``
    - ``if (pthread_mutex_trylock(&m))`` -> ``succeeds_when_true=False``
    """
    if _depth > 10 or not isinstance(cond_val, IRRegister):
        return None
    if cond_val in trylock_regs:
        return trylock_regs[cond_val]
    entry = def_map.get(cond_val)
    if entry is None:
        return None
    _, ins = entry

    if ins.opcode in (IROpcode.COPY, IROpcode.CAST) and ins.operands:
        return resolve_trylock_condition(fn, ins.operands[0], trylock_regs, def_map, _depth + 1)

    if ins.opcode == IROpcode.LNOT and ins.operands:
        inner = resolve_trylock_condition(fn, ins.operands[0], trylock_regs, def_map, _depth + 1)
        return inner.invert() if inner is not None else None

    if ins.opcode in (IROpcode.CMP_EQ, IROpcode.CMP_NE) and len(ins.operands) >= 2:
        lhs, rhs = ins.operands[0], ins.operands[1]
        reg_op: Optional[IRValue] = None
        const_val: Optional[int] = None
        if isinstance(lhs, IRConst) and isinstance(lhs.value, (int, bool)):
            const_val = int(lhs.value)
            reg_op = rhs
        elif isinstance(rhs, IRConst) and isinstance(rhs.value, (int, bool)):
            const_val = int(rhs.value)
            reg_op = lhs
        if reg_op is not None and const_val is not None:
            inner = resolve_trylock_condition(fn, reg_op, trylock_regs, def_map, _depth + 1)
            if inner is not None:
                # Trylock returns 0 on success.
                # If inner has succeeds_when_true=False (raw trylock result: 0=acquired, !=0=failed):
                #   CMP_EQ(raw, 0) -> True iff acquired -> flip to succeeds_when_true=True
                #   CMP_NE(raw, 0) -> True iff failed -> keep succeeds_when_true=False
                # If inner came from a boolean wrapper (succeeds_when_true=True, i.e., 1=acquired):
                #   CMP_NE(bool, 0) -> keep; CMP_EQ(bool, 0) -> invert.
                if const_val == 0:
                    return inner.invert() if ins.opcode == IROpcode.CMP_EQ else inner
                return inner if ins.opcode == IROpcode.CMP_EQ else inner.invert()

    if ins.opcode == IROpcode.PHI:
        # Handle short-circuit `&&` phi: [(lhs_blk, false), (rhs_blk, rhs_val)]
        non_const: List[TrylockPolarity] = []
        has_false = False
        for _, inc in ins.phi_incoming:
            if isinstance(inc, IRConst) and not bool(inc.value):
                has_false = True
            else:
                pol = resolve_trylock_condition(fn, inc, trylock_regs, def_map, _depth + 1)
                if pol is not None:
                    non_const.append(pol)
        if has_false and len(non_const) == 1:
            return non_const[0]

    return None


__all__ = [
    "AccessStep",
    "CondVarId",
    "LockAcquisitionMode",
    "LockEdgeContext",
    "LockEquivalenceRegistry",
    "LockId",
    "MemoryLocationId",
    "PointerTargetResolver",
    "ProgramPoint",
    "SymbolicTarget",
    "TargetOriginKind",
    "ThreadContext",
    "TrylockPolarity",
    "resolve_trylock_condition",
]
