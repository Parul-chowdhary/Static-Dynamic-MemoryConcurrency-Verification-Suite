"""Whole-program Steensgaard + Andersen Field-Sensitive Points-To Analysis over Custom SSA IR."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from .ir import (
    IRConst,
    IRFunction,
    IRFunctionRef,
    IRGlobalRef,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRValue,
)


class MemoryRegionKind(str, Enum):
    STACK_ALLOCA = "stack"
    HEAP_ALLOC = "heap"
    GLOBAL_VAR = "global"
    FUNCTION_OBJ = "function"
    PARAM_EXTERNAL = "param_ext"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AbstractLocation:
    """Canonical abstract memory object / field-sensitive sub-region."""

    loc_id: str
    kind: MemoryRegionKind
    function_name: str
    field_path: Tuple[str, ...] = ()
    is_summary: bool = False  # True if allocation occurs inside loop or multiple contexts
    alloc_size: Optional[int] = None

    def with_field(self, field_name: str) -> AbstractLocation:
        return AbstractLocation(
            loc_id=self.loc_id,
            kind=self.kind,
            function_name=self.function_name,
            field_path=self.field_path + (field_name,),
            is_summary=self.is_summary,
            alloc_size=self.alloc_size,
        )

    def base_object(self) -> AbstractLocation:
        return AbstractLocation(
            loc_id=self.loc_id,
            kind=self.kind,
            function_name=self.function_name,
            field_path=(),
            is_summary=self.is_summary,
            alloc_size=self.alloc_size,
        )

    def __str__(self) -> str:
        if self.field_path:
            return f"{self.loc_id}.{'.'.join(self.field_path)}"
        return self.loc_id


@dataclass
class PointsToResult:
    """Whole-program points-to graph query interface."""

    reg_pts: Dict[Tuple[str, str], Set[AbstractLocation]] = field(default_factory=dict)
    mem_pts: Dict[AbstractLocation, Set[AbstractLocation]] = field(default_factory=dict)
    all_locations: Dict[str, AbstractLocation] = field(default_factory=dict)
    escaped_locations: Set[AbstractLocation] = field(default_factory=set)
    thread_shared_locations: Set[AbstractLocation] = field(default_factory=set)

    def points_to_reg(self, fn_name: str, reg: IRRegister) -> FrozenSet[AbstractLocation]:
        return frozenset(self.reg_pts.get((fn_name, reg.full_name), set()))

    def points_to_val(self, fn_name: str, val: IRValue) -> FrozenSet[AbstractLocation]:
        if isinstance(val, IRRegister):
            return self.points_to_reg(fn_name, val)
        if isinstance(val, IRGlobalRef):
            loc = self.all_locations.get(f"global:{val.name}")
            return frozenset({loc} if loc else set())
        if isinstance(val, IRFunctionRef):
            loc = self.all_locations.get(f"fn:{val.name}")
            return frozenset({loc} if loc else set())
        return frozenset()

    def may_alias(self, fn1: str, v1: IRValue, fn2: str, v2: IRValue) -> bool:
        p1 = self.points_to_val(fn1, v1)
        p2 = self.points_to_val(fn2, v2)
        if not p1 or not p2:
            return False
        return bool(p1 & p2)

    def must_alias_singleton(self, fn_name: str, v1: IRValue, v2: IRValue) -> bool:
        p1 = self.points_to_val(fn_name, v1)
        p2 = self.points_to_val(fn_name, v2)
        if len(p1) == 1 and p1 == p2:
            loc = next(iter(p1))
            return not loc.is_summary
        return False


class AndersenPointsToAnalyzer:
    """Inclusion-based field-sensitive Andersen points-to solver across SSA IR."""

    def __init__(self, module: IRModule) -> None:
        self.module = module
        self.result = PointsToResult()

    def solve(self) -> PointsToResult:
        # 1. Seed global objects and function objects
        for gname, gvar in self.module.globals.items():
            loc = AbstractLocation(
                loc_id=f"global:{gname}",
                kind=MemoryRegionKind.GLOBAL_VAR,
                function_name="<global>",
                alloc_size=gvar.value_type.size_bytes(self.module.type_registry.layout),
            )
            self.result.all_locations[loc.loc_id] = loc
            self.result.thread_shared_locations.add(loc)

        for fname in self.module.function_order:
            loc = AbstractLocation(
                loc_id=f"fn:{fname}",
                kind=MemoryRegionKind.FUNCTION_OBJ,
                function_name=fname,
            )
            self.result.all_locations[loc.loc_id] = loc

        # 2. Seed allocation sites & parameter symbolic objects
        for fn in self.module.defined_functions():
            for param in fn.parameters:
                if param.ir_type.is_pointer():
                    ploc = AbstractLocation(
                        loc_id=f"param:{fn.name}.{param.name}",
                        kind=MemoryRegionKind.PARAM_EXTERNAL,
                        function_name=fn.name,
                        is_summary=True,
                    )
                    self.result.all_locations[ploc.loc_id] = ploc
                    self.result.reg_pts.setdefault((fn.name, param.register.full_name), set()).add(ploc)

            for blk_lbl, ins in fn.all_instructions():
                if ins.result is None:
                    continue
                key = (fn.name, ins.result.full_name)
                if ins.opcode == IROpcode.ALLOCA:
                    sz = ins.alloc_size_bytes
                    loc = AbstractLocation(
                        loc_id=f"stack:{fn.name}.{ins.result.name}",
                        kind=MemoryRegionKind.STACK_ALLOCA,
                        function_name=fn.name,
                        alloc_size=sz,
                    )
                    self.result.all_locations[loc.loc_id] = loc
                    self.result.reg_pts.setdefault(key, set()).add(loc)
                elif ins.opcode in (IROpcode.MALLOC, IROpcode.CALLOC):
                    sz = None
                    if ins.opcode == IROpcode.MALLOC and ins.operands and isinstance(ins.operands[0], IRConst):
                        if isinstance(ins.operands[0].value, int):
                            sz = ins.operands[0].value
                    loc = AbstractLocation(
                        loc_id=f"heap:{fn.name}#{ins.instr_id}",
                        kind=MemoryRegionKind.HEAP_ALLOC,
                        function_name=fn.name,
                        is_summary=(blk_lbl != fn.entry_block),
                        alloc_size=sz,
                    )
                    self.result.all_locations[loc.loc_id] = loc
                    self.result.reg_pts.setdefault(key, set()).add(loc)

        # 3. Fixed-point constraint propagation (Subset + Load + Store + GEP + Call + ThreadSpawn)
        changed = True
        iterations = 0
        while changed and iterations < 128:
            changed = False
            iterations += 1
            for fn in self.module.defined_functions():
                for _, ins in fn.all_instructions():
                    if self._propagate_instruction(fn, ins):
                        changed = True

        # 4. Compute thread-escaped locations (reachable from globals or thread_spawn args)
        self._compute_thread_escapes()
        return self.result

    def _add_reg_pts(self, fn_name: str, reg: IRRegister, locs: Set[AbstractLocation]) -> bool:
        if not locs:
            return False
        key = (fn_name, reg.full_name)
        cur = self.result.reg_pts.setdefault(key, set())
        before = len(cur)
        cur.update(locs)
        return len(cur) > before

    def _val_pts(self, fn_name: str, val: IRValue) -> Set[AbstractLocation]:
        if isinstance(val, IRRegister):
            return set(self.result.reg_pts.get((fn_name, val.full_name), set()))
        if isinstance(val, IRGlobalRef):
            loc = self.result.all_locations.get(f"global:{val.name}")
            return {loc} if loc else set()
        if isinstance(val, IRFunctionRef):
            loc = self.result.all_locations.get(f"fn:{val.name}")
            return {loc} if loc else set()
        return set()

    def _propagate_instruction(self, fn: IRFunction, ins: IRInstruction) -> bool:
        changed = False
        fname = fn.name

        if ins.opcode in (IROpcode.COPY, IROpcode.CAST) and ins.result is not None and ins.operands:
            pts = self._val_pts(fname, ins.operands[0])
            if self._add_reg_pts(fname, ins.result, pts):
                changed = True

        elif ins.opcode == IROpcode.PHI and ins.result is not None:
            for _, v in ins.phi_incoming:
                if self._add_reg_pts(fname, ins.result, self._val_pts(fname, v)):
                    changed = True

        elif ins.opcode == IROpcode.SELECT and ins.result is not None and len(ins.operands) >= 3:
            for op in ins.operands[1:3]:
                if self._add_reg_pts(fname, ins.result, self._val_pts(fname, op)):
                    changed = True

        elif ins.opcode == IROpcode.GEP and ins.result is not None and ins.operands:
            base_pts = self._val_pts(fname, ins.operands[0])
            if ins.field_name:
                derived = {loc.with_field(ins.field_name) for loc in base_pts}
                for d in derived:
                    self.result.all_locations.setdefault(d.loc_id + "." + ".".join(d.field_path), d)
                if self._add_reg_pts(fname, ins.result, derived):
                    changed = True
            else:
                if self._add_reg_pts(fname, ins.result, base_pts):
                    changed = True

        elif ins.opcode == IROpcode.STORE and len(ins.operands) >= 2:
            val_pts = self._val_pts(fname, ins.operands[0])
            dst_pts = self._val_pts(fname, ins.operands[1])
            for dst_loc in dst_pts:
                mset = self.result.mem_pts.setdefault(dst_loc, set())
                before = len(mset)
                mset.update(val_pts)
                if len(mset) > before:
                    changed = True

        elif ins.opcode == IROpcode.LOAD and ins.result is not None and ins.operands:
            src_pts = self._val_pts(fname, ins.operands[0])
            loaded: Set[AbstractLocation] = set()
            for src_loc in src_pts:
                loaded.update(self.result.mem_pts.get(src_loc, set()))
            if self._add_reg_pts(fname, ins.result, loaded):
                changed = True

        elif ins.opcode == IROpcode.REALLOC and ins.result is not None and ins.operands:
            pts = self._val_pts(fname, ins.operands[0])
            loc = AbstractLocation(
                loc_id=f"heap:{fname}#{ins.instr_id}",
                kind=MemoryRegionKind.HEAP_ALLOC,
                function_name=fname,
                is_summary=True,
            )
            self.result.all_locations[loc.loc_id] = loc
            if self._add_reg_pts(fname, ins.result, pts | {loc}):
                changed = True

        elif ins.opcode == IROpcode.CALL and ins.callee_name:
            callee = self.module.get_function(ins.callee_name)
            if callee is not None and not callee.is_declaration:
                for idx, arg in enumerate(ins.operands):
                    if idx < len(callee.parameters):
                        apts = self._val_pts(fname, arg)
                        if self._add_reg_pts(callee.name, callee.parameters[idx].register, apts):
                            changed = True
                if ins.result is not None:
                    ret_pts = self._collect_return_pts(callee)
                    if self._add_reg_pts(fname, ins.result, ret_pts):
                        changed = True

        elif ins.opcode == IROpcode.THREAD_SPAWN and len(ins.operands) >= 4:
            # pthread_create(th, attr, fn_ptr, arg) -> arg passes to parameter 0 of fn_ptr
            fn_targets: List[str] = []
            if ins.callee_name:
                fn_targets.append(ins.callee_name)
            for fl in self._val_pts(fname, ins.operands[2]):
                if fl.kind == MemoryRegionKind.FUNCTION_OBJ and fl.function_name not in fn_targets:
                    fn_targets.append(fl.function_name)
            arg_pts = self._val_pts(fname, ins.operands[3])
            for tgt_name in fn_targets:
                callee = self.module.get_function(tgt_name)
                if callee is not None and callee.parameters:
                    if self._add_reg_pts(callee.name, callee.parameters[0].register, arg_pts):
                        changed = True
                self.result.thread_shared_locations.update(arg_pts)

        return changed

    def _collect_return_pts(self, fn: IRFunction) -> Set[AbstractLocation]:
        pts: Set[AbstractLocation] = set()
        for _, ins in fn.all_instructions():
            if ins.opcode == IROpcode.RET and ins.operands:
                pts.update(self._val_pts(fn.name, ins.operands[0]))
        return pts

    def _compute_thread_escapes(self) -> None:
        work = list(self.result.thread_shared_locations)
        visited: Set[AbstractLocation] = set(work)
        while work:
            loc = work.pop()
            self.result.escaped_locations.add(loc)
            for child in self.result.mem_pts.get(loc, set()):
                if child not in visited:
                    visited.add(child)
                    work.append(child)
            # Also mark field sub-locations of shared base objects
            base = loc.base_object()
            for candidate in list(self.result.mem_pts.keys()):
                if candidate.base_object() == base and candidate not in visited:
                    visited.add(candidate)
                    work.append(candidate)
        self.result.thread_shared_locations = visited
