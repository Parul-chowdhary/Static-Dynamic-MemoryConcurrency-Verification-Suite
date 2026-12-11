"""Symbolic Memory Model with Copy-on-Write Byte/Word Store and Safety Checkers.

Implements:
- `SymbolicPointer(base_id, offset_expr)` with symbolic/concrete base resolution
- `MemoryObject` supporting concrete sparse fast-path + lazy `SymArray` fallback
  + shadow pointer preservation (`stored_pointers`)
- Copy-on-Write `SymbolicMemory` cloning across path forks
- Solver-backed multi-target pointer resolution
- Safety detectors: NULL dereference, Use-After-Free, Double-Free, Invalid-Free,
  Buffer Overflow / Underflow, Uninitialized Read, Alloc Size Overflow,
  Dangling Stack Return, and Reachability-based Heap Memory Leak detection
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ..core.diagnostics import BugCategory
from ..core.source import SourceSpan
from ..frontend.points_to_prepass import MemoryRegionKind
from .expr import (
    ExprOp,
    SymArray,
    SymBV,
    SymBool,
    SymExpr,
    array_var,
    bv_add,
    bv_concat,
    bv_const,
    bv_extract,
    bv_sge,
    bv_slt,
    bv_sort,
    bv_ugt,
    bv_ult,
    bv_var,
    const_array,
    eq,
    land,
    lor,
    mask_bv,
    neq,
    select,
    store,
)
from .smt_solver import SMTSolver, SatResult


@dataclass(frozen=True)
class SymbolicPointer:
    """Symbolic pointer represented as `(base_object_id, byte_offset)`."""

    base_id: Union[int, SymBV]
    offset_expr: SymBV

    @classmethod
    def null(cls) -> SymbolicPointer:
        return cls(0, bv_const(0, 64))

    @classmethod
    def from_obj(cls, obj_id: int, offset: int = 0) -> SymbolicPointer:
        return cls(obj_id, bv_const(offset, 64))

    @property
    def base_bv(self) -> SymBV:
        if isinstance(self.base_id, int):
            return bv_const(self.base_id, 64)
        return self.base_id

    @property
    def concrete_base(self) -> Optional[int]:
        if isinstance(self.base_id, int):
            return self.base_id
        return self.base_id.bv_value

    @property
    def concrete_offset(self) -> Optional[int]:
        return self.offset_expr.signed_value

    @property
    def is_definitely_null(self) -> bool:
        return self.concrete_base == 0

    def add_offset(self, delta: Union[int, SymBV]) -> SymbolicPointer:
        if isinstance(delta, int):
            delta_bv = bv_const(delta, 64)
        elif delta.width != 64:
            delta_bv = bv_const(delta.signed_value, 64) if delta.signed_value is not None else delta
        else:
            delta_bv = delta
        return SymbolicPointer(self.base_id, bv_add(self.offset_expr, delta_bv))

    def is_null_cond(self) -> SymBool:
        return eq(self.base_bv, 0)

    def eq_cond(self, other: SymbolicPointer) -> SymBool:
        return land(eq(self.base_bv, other.base_bv), eq(self.offset_expr, other.offset_expr))

    def candidate_bases(self) -> List[int]:
        """Collect all static constant object IDs appearing in `base_id`."""
        if isinstance(self.base_id, int):
            return [self.base_id]
        found: List[int] = []
        seen: Set[int] = set()
        stack: List[SymExpr] = [self.base_id]
        while stack:
            node = stack.pop()
            if node.op == ExprOp.BV_CONST:
                v = int(node.payload)
                if v not in seen:
                    seen.add(v)
                    found.append(v)
            elif node.op == ExprOp.ITE:
                stack.append(node.children[1])
                stack.append(node.children[2])
        return found

    @staticmethod
    def ite_ptr(cond: SymBool, t_ptr: SymbolicPointer, e_ptr: SymbolicPointer) -> SymbolicPointer:
        if cond.is_true:
            return t_ptr
        if cond.is_false:
            return e_ptr
        if t_ptr.base_bv is e_ptr.base_bv and t_ptr.offset_expr is e_ptr.offset_expr:
            return t_ptr
        from .expr import ite

        b = ite(cond, t_ptr.base_bv, e_ptr.base_bv)
        o = ite(cond, t_ptr.offset_expr, e_ptr.offset_expr)
        assert isinstance(b, SymBV) and isinstance(o, SymBV)
        cb = b.bv_value
        return SymbolicPointer(cb if cb is not None else b, o)


@dataclass(slots=True)
class MemorySafetyFinding:
    """Finding produced by symbolic memory validation."""

    category: BugCategory
    message: str
    failing_condition: Optional[SymBool] = None
    model: Dict[str, Any] = field(default_factory=dict)
    obj_id: Optional[int] = None
    alloc_span: Optional[SourceSpan] = None
    free_span: Optional[SourceSpan] = None
    leaked_bytes: Optional[int] = None


@dataclass
class MemoryObject:
    """Single allocation unit (stack frame slot, heap block, global, or external arg)."""

    obj_id: int
    name: str
    region: MemoryRegionKind
    size_expr: SymBV
    alloc_fn: str = ""
    alloc_span: Optional[SourceSpan] = None
    free_span: Optional[SourceSpan] = None
    is_freed: bool = False
    is_dead_stack: bool = False
    default_zero: bool = False
    has_symbolic_write: bool = False
    is_sync_object: bool = False

    concrete_bytes: Dict[int, int] = field(default_factory=dict)
    sym_bytes: Dict[int, SymBV] = field(default_factory=dict)
    initialized_bytes: Set[int] = field(default_factory=set)
    sym_array: Optional[SymArray] = None
    stored_pointers: Dict[int, SymbolicPointer] = field(default_factory=dict)
    sym_stored_pointers: List[Tuple[SymBV, SymbolicPointer]] = field(default_factory=list)

    @property
    def concrete_size(self) -> Optional[int]:
        return self.size_expr.bv_value

    def clone(self) -> MemoryObject:
        return MemoryObject(
            obj_id=self.obj_id,
            name=self.name,
            region=self.region,
            size_expr=self.size_expr,
            alloc_fn=self.alloc_fn,
            alloc_span=self.alloc_span,
            free_span=self.free_span,
            is_freed=self.is_freed,
            is_dead_stack=self.is_dead_stack,
            default_zero=self.default_zero,
            has_symbolic_write=self.has_symbolic_write,
            is_sync_object=self.is_sync_object,
            concrete_bytes=dict(self.concrete_bytes),
            sym_bytes=dict(self.sym_bytes),
            initialized_bytes=set(self.initialized_bytes),
            sym_array=self.sym_array,
            stored_pointers=dict(self.stored_pointers),
            sym_stored_pointers=list(self.sym_stored_pointers),
        )

    def ensure_sym_array(self) -> SymArray:
        """Materialize symbolic byte array lazily when symbolic-offset access occurs."""
        if self.sym_array is not None:
            return self.sym_array
        if self.default_zero:
            arr: SymArray = const_array(bv_sort(64), bv_const(0, 8))
        else:
            arr = array_var(f"__mem_{self.obj_id}", bv_sort(64), bv_sort(8))
        for off, bval in self.concrete_bytes.items():
            arr = store(arr, bv_const(off, 64), bv_const(bval, 8))
        for off, sbval in self.sym_bytes.items():
            arr = store(arr, bv_const(off, 64), sbval)
        self.sym_array = arr
        return arr


class SymbolicMemory:
    """Copy-on-Write symbolic heap/stack/global memory with solver-backed safety checks."""

    def __init__(self, solver_timeout_ms: int = 2000) -> None:
        self.solver_timeout_ms = solver_timeout_ms
        self._objects: Dict[int, MemoryObject] = {}
        self._owned: Set[int] = set()  # Object IDs mutable in this CoW branch
        self._next_obj_id: int = 1
        self._global_ptrs: Dict[str, SymbolicPointer] = {}
        self._fn_ptrs: Dict[str, SymbolicPointer] = {}
        self._uninit_counter: int = 0
        self._leaked_reported: Set[int] = set()

    def clone(self) -> SymbolicMemory:
        """Fast Copy-on-Write clone sharing unmodified MemoryObject dicts."""
        mem = SymbolicMemory(solver_timeout_ms=self.solver_timeout_ms)
        mem._objects = dict(self._objects)
        mem._owned = set()  # Mark both parent & child CoW-shared!
        self._owned.clear()
        mem._next_obj_id = self._next_obj_id
        mem._global_ptrs = dict(self._global_ptrs)
        mem._fn_ptrs = dict(self._fn_ptrs)
        mem._uninit_counter = self._uninit_counter
        mem._leaked_reported = set(self._leaked_reported)
        return mem

    def _mut_obj(self, obj_id: int) -> MemoryObject:
        obj = self._objects[obj_id]
        if obj_id not in self._owned:
            obj = obj.clone()
            self._objects[obj_id] = obj
            self._owned.add(obj_id)
        return obj

    def get_obj(self, obj_id: int) -> Optional[MemoryObject]:
        return self._objects.get(obj_id)

    def all_objects(self) -> Iterable[MemoryObject]:
        return self._objects.values()

    def allocate(
        self,
        name: str,
        region: MemoryRegionKind,
        size_expr: Union[int, SymBV],
        alloc_fn: str = "",
        span: Optional[SourceSpan] = None,
        default_zero: bool = False,
        is_sync_object: bool = False,
    ) -> SymbolicPointer:
        """Allocate a fresh MemoryObject and return a pointer to offset 0."""
        oid = self._next_obj_id
        self._next_obj_id += 1
        sz_bv = bv_const(max(0, size_expr), 64) if isinstance(size_expr, int) else size_expr
        if sz_bv.width != 64:
            from .expr import bv_zext

            sz_bv = bv_zext(sz_bv, 64) if sz_bv.width < 64 else bv_extract(sz_bv, 63, 0)
        obj = MemoryObject(
            obj_id=oid,
            name=name,
            region=region,
            size_expr=sz_bv,
            alloc_fn=alloc_fn,
            alloc_span=span,
            default_zero=default_zero,
            is_sync_object=is_sync_object,
        )
        self._objects[oid] = obj
        self._owned.add(oid)
        return SymbolicPointer(oid, bv_const(0, 64))

    def register_global(self, name: str, ptr: SymbolicPointer) -> None:
        self._global_ptrs[name] = ptr

    def get_global_ptr(self, name: str) -> Optional[SymbolicPointer]:
        return self._global_ptrs.get(name)

    def register_function_ptr(self, name: str, ptr: SymbolicPointer) -> None:
        self._fn_ptrs[name] = ptr

    def get_function_ptr(self, name: str) -> Optional[SymbolicPointer]:
        return self._fn_ptrs.get(name)

    def mark_stack_frame_dead(self, local_obj_ids: Sequence[int]) -> None:
        for oid in local_obj_ids:
            if oid in self._objects:
                obj = self._mut_obj(oid)
                obj.is_dead_stack = True

    def mark_freed(self, oid: int, span: Optional[SourceSpan] = None) -> None:
        if oid in self._objects:
            obj = self._mut_obj(oid)
            obj.is_freed = True
            obj.free_span = span

    # ------------------------------------------------------------------
    # Solver Feasibility Helper
    # ------------------------------------------------------------------

    def _check_cond(
        self, path_constraints: Sequence[SymBool], cond: SymBool
    ) -> Optional[Dict[str, Any]]:
        if cond.is_false:
            return None
        if cond.is_true and not path_constraints:
            return {}
        smt = SMTSolver(timeout_ms=self.solver_timeout_ms)
        for pc in path_constraints:
            smt.add(pc)
        smt.add(cond)
        if smt.check_sat() == SatResult.SAT:
            return smt.get_model()
        return None

    # ------------------------------------------------------------------
    # Pointer Resolution & Memory Safety Checking
    # ------------------------------------------------------------------

    def resolve_targets(
        self, ptr: SymbolicPointer, path_constraints: Sequence[SymBool]
    ) -> List[int]:
        """Return feasible object IDs (including 0 for NULL) that `ptr` may point to."""
        cb = ptr.concrete_base
        if cb is not None:
            return [cb]

        candidates = ptr.candidate_bases()
        feasible: List[int] = []
        if candidates:
            for cid in candidates:
                if self._check_cond(path_constraints, eq(ptr.base_bv, cid)) is not None:
                    feasible.append(cid)
            return feasible

        # Fully unconstrained symbolic base ID: enumerate up to 16 feasible IDs
        smt = SMTSolver(timeout_ms=self.solver_timeout_ms)
        for pc in path_constraints:
            smt.add(pc)
        for _ in range(16):
            if smt.check_sat() != SatResult.SAT:
                break
            m = smt.get_model()
            val = smt.eval_expr(ptr.base_bv)
            feasible.append(int(val))
            smt.add(neq(ptr.base_bv, int(val)))
        return feasible

    def check_access(
        self,
        ptr: SymbolicPointer,
        access_bytes: int,
        is_write: bool,
        path_constraints: Sequence[SymBool],
    ) -> Tuple[List[MemorySafetyFinding], List[int]]:
        """Validate a read or write of `access_bytes` through `ptr`.

        Returns `(findings, feasible_non_null_obj_ids)`.
        """
        findings: List[MemorySafetyFinding] = []
        valid_targets: List[int] = []
        targets = self.resolve_targets(ptr, path_constraints)

        for oid in targets:
            base_cond = eq(ptr.base_bv, oid)
            if oid == 0:
                model = self._check_cond(path_constraints, base_cond)
                if model is not None:
                    findings.append(
                        MemorySafetyFinding(
                            category=BugCategory.NULL_DEREFERENCE,
                            message="Null pointer dereference",
                            failing_condition=base_cond,
                            model=model,
                            obj_id=0,
                        )
                    )
                continue

            obj = self._objects.get(oid)
            if obj is None:
                continue

            # 1. Lifetime check (UAF / dead stack access)
            if obj.is_freed or obj.is_dead_stack:
                model = self._check_cond(path_constraints, base_cond)
                if model is not None:
                    cat = (
                        BugCategory.DANGLING_STACK_RETURN
                        if obj.is_dead_stack
                        else BugCategory.USE_AFTER_FREE
                    )
                    kind_desc = "stack frame that has returned" if obj.is_dead_stack else "freed heap memory"
                    findings.append(
                        MemorySafetyFinding(
                            category=cat,
                            message=f"Use-after-free: access to '{obj.name}' ({kind_desc})",
                            failing_condition=base_cond,
                            model=model,
                            obj_id=oid,
                            alloc_span=obj.alloc_span,
                            free_span=obj.free_span,
                        )
                    )
                continue

            valid_targets.append(oid)

            # 2. Bounds check (underflow & overflow)
            off_expr = ptr.offset_expr
            c_off = ptr.concrete_offset
            c_sz = obj.concrete_size
            if c_off is not None and c_sz is not None:
                if c_off < 0:
                    model = self._check_cond(path_constraints, base_cond)
                    if model is not None:
                        findings.append(
                            MemorySafetyFinding(
                                category=BugCategory.BUFFER_UNDERFLOW,
                                message=(
                                    f"Buffer underflow on '{obj.name}': "
                                    f"offset {c_off} < 0"
                                ),
                                failing_condition=base_cond,
                                model=model,
                                obj_id=oid,
                                alloc_span=obj.alloc_span,
                            )
                        )
                elif c_off + access_bytes > c_sz:
                    model = self._check_cond(path_constraints, base_cond)
                    if model is not None:
                        findings.append(
                            MemorySafetyFinding(
                                category=BugCategory.BUFFER_OVERFLOW,
                                message=(
                                    f"Buffer overflow on '{obj.name}': "
                                    f"access [{c_off}, {c_off + access_bytes}) exceeds size {c_sz}"
                                ),
                                failing_condition=base_cond,
                                model=model,
                                obj_id=oid,
                                alloc_span=obj.alloc_span,
                            )
                        )
            else:
                # Symbolic offset or symbolic allocation size
                underflow_cond = land(base_cond, bv_slt(off_expr, 0))
                uf_model = self._check_cond(path_constraints, underflow_cond)
                if uf_model is not None:
                    findings.append(
                        MemorySafetyFinding(
                            category=BugCategory.BUFFER_UNDERFLOW,
                            message=f"Symbolic buffer underflow on '{obj.name}'",
                            failing_condition=underflow_cond,
                            model=uf_model,
                            obj_id=oid,
                            alloc_span=obj.alloc_span,
                        )
                    )

                end_expr = bv_add(off_expr, access_bytes)
                overflow_cond = land(
                    base_cond,
                    bv_sge(off_expr, 0),
                    lor(bv_ult(end_expr, off_expr), bv_ugt(end_expr, obj.size_expr)),
                )
                of_model = self._check_cond(path_constraints, overflow_cond)
                if of_model is not None:
                    findings.append(
                        MemorySafetyFinding(
                            category=BugCategory.BUFFER_OVERFLOW,
                            message=(
                                f"Buffer overflow on '{obj.name}': "
                                f"symbolic access of {access_bytes} bytes exceeds object bounds"
                            ),
                            failing_condition=overflow_cond,
                            model=of_model,
                            obj_id=oid,
                            alloc_span=obj.alloc_span,
                        )
                    )

            # 3. Uninitialized read check (concrete reads from uninitialized stack/heap)
            if (
                not is_write
                and not obj.default_zero
                and not obj.has_symbolic_write
                and c_off is not None
                and c_off >= 0
                and (c_sz is None or c_off + access_bytes <= c_sz)
            ):
                missing = any((c_off + b) not in obj.initialized_bytes for b in range(access_bytes))
                if missing:
                    model = self._check_cond(path_constraints, base_cond)
                    if model is not None:
                        findings.append(
                            MemorySafetyFinding(
                                category=BugCategory.UNINITIALIZED_READ,
                                message=(
                                    f"Read of uninitialized memory from '{obj.name}' "
                                    f"at offset {c_off}"
                                ),
                                failing_condition=base_cond,
                                model=model,
                                obj_id=oid,
                                alloc_span=obj.alloc_span,
                            )
                        )

        return findings, valid_targets

    def check_free(
        self,
        ptr: SymbolicPointer,
        path_constraints: Sequence[SymBool],
    ) -> Tuple[List[MemorySafetyFinding], List[int]]:
        """Validate `free(ptr)`. Returns `(findings, objects_to_free)`."""
        findings: List[MemorySafetyFinding] = []
        to_free: List[int] = []
        targets = self.resolve_targets(ptr, path_constraints)

        for oid in targets:
            if oid == 0:
                # free(NULL) is guaranteed safe no-op by C standard
                continue
            base_cond = eq(ptr.base_bv, oid)
            obj = self._objects.get(oid)
            if obj is None:
                continue

            if obj.region != MemoryRegionKind.HEAP_ALLOC:
                model = self._check_cond(path_constraints, base_cond)
                if model is not None:
                    findings.append(
                        MemorySafetyFinding(
                            category=BugCategory.INVALID_FREE,
                            message=(
                                f"Invalid free of non-heap {obj.region.value} object '{obj.name}'"
                            ),
                            failing_condition=base_cond,
                            model=model,
                            obj_id=oid,
                            alloc_span=obj.alloc_span,
                        )
                    )
                continue

            if obj.is_freed:
                model = self._check_cond(path_constraints, base_cond)
                if model is not None:
                    findings.append(
                        MemorySafetyFinding(
                            category=BugCategory.DOUBLE_FREE,
                            message=f"Double free of heap allocation '{obj.name}'",
                            failing_condition=base_cond,
                            model=model,
                            obj_id=oid,
                            alloc_span=obj.alloc_span,
                            free_span=obj.free_span,
                        )
                    )
                continue

            # Check interior pointer free (offset != 0)
            nonzero_off = land(base_cond, neq(ptr.offset_expr, 0))
            nz_model = self._check_cond(path_constraints, nonzero_off)
            if nz_model is not None:
                findings.append(
                    MemorySafetyFinding(
                        category=BugCategory.INVALID_FREE,
                        message=f"Invalid free of non-base pointer into '{obj.name}'",
                        failing_condition=nonzero_off,
                        model=nz_model,
                        obj_id=oid,
                        alloc_span=obj.alloc_span,
                    )
                )
            else:
                to_free.append(oid)

        return findings, to_free

    # ------------------------------------------------------------------
    # Byte-Level Load / Store / Bulk Memory Operations
    # ------------------------------------------------------------------

    def store_value(
        self,
        oid: int,
        offset_expr: SymBV,
        val: Union[SymBV, SymBool, SymbolicPointer],
        num_bytes: int,
    ) -> None:
        """Write scalar BV/Bool or SymbolicPointer into object `oid` at `offset_expr`."""
        obj = self._mut_obj(oid)
        c_off = offset_expr.signed_value

        if isinstance(val, SymbolicPointer):
            if c_off is not None:
                obj.stored_pointers[c_off] = val
            else:
                obj.sym_stored_pointers.append((offset_expr, val))
            # Also store placeholder bytes so initialized_bytes stays accurate
            if val.concrete_base is not None and val.concrete_offset is not None and c_off is not None:
                pseudo_addr = (val.concrete_base << 32) | mask_bv(val.concrete_offset, 32)
                bv_val = bv_const(pseudo_addr, num_bytes * 8)
            else:
                bv_val = bv_const(0xDEAD_BEEF, num_bytes * 8)
        elif isinstance(val, SymBool):
            from .expr import ite

            bv_val = ite(val, bv_const(1, num_bytes * 8), bv_const(0, num_bytes * 8))  # type: ignore[assignment]
        else:
            bv_val = val
            if c_off is not None:
                obj.stored_pointers.pop(c_off, None)

        target_bits = num_bytes * 8
        if bv_val.width != target_bits:
            from .expr import bv_zext

            bv_val = (
                bv_zext(bv_val, target_bits)
                if bv_val.width < target_bits
                else bv_extract(bv_val, target_bits - 1, 0)
            )

        if c_off is not None and c_off >= 0:
            c_val = bv_val.bv_value
            for b in range(num_bytes):
                byte_off = c_off + b
                obj.initialized_bytes.add(byte_off)
                if c_val is not None:
                    bval = (c_val >> (8 * b)) & 0xFF
                    obj.concrete_bytes[byte_off] = bval
                    obj.sym_bytes.pop(byte_off, None)
                    if obj.sym_array is not None:
                        obj.sym_array = store(obj.sym_array, bv_const(byte_off, 64), bv_const(bval, 8))
                else:
                    sb = bv_extract(bv_val, 8 * b + 7, 8 * b)
                    obj.sym_bytes[byte_off] = sb
                    obj.concrete_bytes.pop(byte_off, None)
                    if obj.sym_array is not None:
                        obj.sym_array = store(obj.sym_array, bv_const(byte_off, 64), sb)
        else:
            obj.has_symbolic_write = True
            arr = obj.ensure_sym_array()
            for b in range(num_bytes):
                sb = bv_extract(bv_val, 8 * b + 7, 8 * b)
                arr = store(arr, bv_add(offset_expr, b), sb)
            obj.sym_array = arr

    def load_value(
        self,
        oid: int,
        offset_expr: SymBV,
        num_bytes: int,
        expect_pointer: bool = False,
    ) -> Union[SymBV, SymbolicPointer]:
        """Read scalar BV or SymbolicPointer from object `oid` at `offset_expr`."""
        obj = self._objects[oid]
        c_off = offset_expr.signed_value

        if expect_pointer:
            if c_off is not None and c_off in obj.stored_pointers:
                return obj.stored_pointers[c_off]
            if obj.sym_stored_pointers:
                res_ptr = (
                    obj.stored_pointers[c_off]
                    if (c_off is not None and c_off in obj.stored_pointers)
                    else SymbolicPointer.null()
                )
                for wr_off, wr_ptr in obj.sym_stored_pointers:
                    res_ptr = SymbolicPointer.ite_ptr(eq(offset_expr, wr_off), wr_ptr, res_ptr)
                return res_ptr

        byte_exprs: List[SymBV] = []
        if c_off is not None and obj.sym_array is None:
            all_concrete = True
            concrete_acc = 0
            for b in range(num_bytes):
                bo = c_off + b
                if bo in obj.concrete_bytes:
                    bv = obj.concrete_bytes[bo]
                    concrete_acc |= bv << (8 * b)
                    byte_exprs.append(bv_const(bv, 8))
                elif bo in obj.sym_bytes:
                    all_concrete = False
                    byte_exprs.append(obj.sym_bytes[bo])
                elif obj.default_zero:
                    byte_exprs.append(bv_const(0, 8))
                else:
                    all_concrete = False
                    self._uninit_counter += 1
                    byte_exprs.append(bv_var(f"__uninit_{oid}_{bo}_{self._uninit_counter}", 8))
            if all_concrete:
                res_bv = bv_const(concrete_acc, num_bytes * 8)
            else:
                res_bv = byte_exprs[-1]
                for b in range(num_bytes - 2, -1, -1):
                    res_bv = bv_concat(res_bv, byte_exprs[b])
        else:
            arr = obj.ensure_sym_array() if obj.sym_array is not None else (
                const_array(bv_sort(64), bv_const(0, 8))
                if obj.default_zero
                else self._mut_obj(oid).ensure_sym_array()
            )
            for b in range(num_bytes):
                sel = select(arr, bv_add(offset_expr, b))
                assert isinstance(sel, SymBV)
                byte_exprs.append(sel)
            res_bv = byte_exprs[-1]
            for b in range(num_bytes - 2, -1, -1):
                res_bv = bv_concat(res_bv, byte_exprs[b])

        if expect_pointer:
            # Loaded integer from non-pointer bytes (e.g. zero-initialized pointer -> NULL)
            c_val = res_bv.bv_value
            if c_val == 0:
                return SymbolicPointer.null()
            return SymbolicPointer(res_bv, bv_const(0, 64))
        return res_bv

    def memset_bytes(self, oid: int, offset_expr: SymBV, byte_val: SymBV, length_expr: SymBV) -> None:
        obj = self._mut_obj(oid)
        c_off = offset_expr.signed_value
        c_len = length_expr.bv_value
        c_byte = byte_val.bv_value
        byte_8 = bv_extract(byte_val, 7, 0) if byte_val.width >= 8 else byte_val

        if c_off is not None and c_len is not None and c_off >= 0 and c_len <= 4096:
            for i in range(c_len):
                bo = c_off + i
                obj.initialized_bytes.add(bo)
                obj.stored_pointers.pop(bo, None)
                if c_byte is not None:
                    bv = c_byte & 0xFF
                    obj.concrete_bytes[bo] = bv
                    obj.sym_bytes.pop(bo, None)
                    if obj.sym_array is not None:
                        obj.sym_array = store(obj.sym_array, bv_const(bo, 64), bv_const(bv, 8))
                else:
                    obj.sym_bytes[bo] = byte_8
                    obj.concrete_bytes.pop(bo, None)
                    if obj.sym_array is not None:
                        obj.sym_array = store(obj.sym_array, bv_const(bo, 64), byte_8)
        else:
            obj.has_symbolic_write = True
            if c_byte == 0 and c_off == 0 and c_len == obj.concrete_size:
                obj.default_zero = True
                obj.concrete_bytes.clear()
                obj.sym_bytes.clear()
                obj.sym_array = None

    def copy_bytes(
        self,
        dst_oid: int,
        dst_off: SymBV,
        src_oid: int,
        src_off: SymBV,
        length_expr: SymBV,
    ) -> None:
        c_dst = dst_off.signed_value
        c_src = src_off.signed_value
        c_len = length_expr.bv_value
        src_snapshot = self._objects[src_oid].clone()
        dst_obj = self._mut_obj(dst_oid)

        if c_dst is not None and c_src is not None and c_len is not None and c_len <= 4096:
            # Copy byte-by-byte from snapshot (handles overlapping memmove cleanly)
            for i in range(c_len):
                sb_off = c_src + i
                db_off = c_dst + i
                if sb_off in src_snapshot.concrete_bytes:
                    bv = src_snapshot.concrete_bytes[sb_off]
                    dst_obj.concrete_bytes[db_off] = bv
                    dst_obj.sym_bytes.pop(db_off, None)
                    dst_obj.initialized_bytes.add(db_off)
                elif sb_off in src_snapshot.sym_bytes:
                    dst_obj.sym_bytes[db_off] = src_snapshot.sym_bytes[sb_off]
                    dst_obj.concrete_bytes.pop(db_off, None)
                    dst_obj.initialized_bytes.add(db_off)
                elif src_snapshot.default_zero:
                    dst_obj.concrete_bytes[db_off] = 0
                    dst_obj.sym_bytes.pop(db_off, None)
                    dst_obj.initialized_bytes.add(db_off)
                elif sb_off in src_snapshot.initialized_bytes:
                    dst_obj.initialized_bytes.add(db_off)
                if sb_off in src_snapshot.stored_pointers:
                    dst_obj.stored_pointers[db_off] = src_snapshot.stored_pointers[sb_off]
        else:
            dst_obj.has_symbolic_write = True

    # ------------------------------------------------------------------
    # Reachability-Based Heap Leak Detection
    # ------------------------------------------------------------------

    def find_unreachable_heap_leaks(
        self,
        live_root_values: Iterable[Any],
        surviving_obj_ids: Iterable[int],
    ) -> List[MemoryObject]:
        """Return unfreed HEAP_ALLOC objects unreachable from live roots & surviving memory."""
        reachable: Set[int] = set()
        work: deque[int] = deque()

        def enqueue_ptr(val: Any) -> None:
            if isinstance(val, SymbolicPointer):
                for cid in val.candidate_bases():
                    if cid > 0 and cid not in reachable:
                        reachable.add(cid)
                        work.append(cid)

        for v in live_root_values:
            enqueue_ptr(v)

        for oid in surviving_obj_ids:
            if oid > 0 and oid not in reachable:
                reachable.add(oid)
                work.append(oid)

        for gptr in self._global_ptrs.values():
            enqueue_ptr(gptr)

        while work:
            oid = work.popleft()
            obj = self._objects.get(oid)
            if obj is None or obj.is_freed or obj.is_dead_stack:
                continue
            for p in obj.stored_pointers.values():
                enqueue_ptr(p)
            for _, p in obj.sym_stored_pointers:
                enqueue_ptr(p)

        leaks: List[MemoryObject] = []
        for oid, obj in sorted(self._objects.items()):
            if (
                obj.region == MemoryRegionKind.HEAP_ALLOC
                and not obj.is_freed
                and oid not in reachable
                and oid not in self._leaked_reported
            ):
                self._leaked_reported.add(oid)
                leaks.append(obj)
        return leaks


__all__ = [
    "MemoryObject",
    "MemorySafetyFinding",
    "SymbolicMemory",
    "SymbolicPointer",
]
