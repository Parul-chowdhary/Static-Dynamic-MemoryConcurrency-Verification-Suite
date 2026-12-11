"""Custom Typed SSA Intermediate Representation (IR) for Memory & Concurrency Verification.

Provides:
- First-class memory allocation/deallocation/pointer instructions
- First-class thread, lock, condvar, semaphore, barrier, and atomic instructions
- First-class verification intrinsics (Assume, Assert, Nondet)
- SSA BasicBlocks with predecessors/successors and DominatorTree integration
- IRPrinter (human-readable SSA dump) and IRVerifier (structural/SSA invariant checker)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.graph import DirectedGraph, DominatorTree
from ..core.source import SourceSpan
from ..core.types import FunctionType, PointerType, Type, TypeRegistry, VoidType


class IROpcode(str, Enum):
    # Arithmetic & Logic
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    SDIV = "sdiv"
    UDIV = "udiv"
    SREM = "srem"
    UREM = "urem"
    AND = "and"
    OR = "or"
    XOR = "xor"
    SHL = "shl"
    LSHR = "lshr"
    ASHR = "ashr"
    NEG = "neg"
    NOT = "not"
    LNOT = "lnot"

    # Comparisons
    CMP_EQ = "cmp_eq"
    CMP_NE = "cmp_ne"
    CMP_SLT = "cmp_slt"
    CMP_SLE = "cmp_sle"
    CMP_SGT = "cmp_sgt"
    CMP_SGE = "cmp_sge"
    CMP_ULT = "cmp_ult"
    CMP_ULE = "cmp_ule"
    CMP_UGT = "cmp_ugt"
    CMP_UGE = "cmp_uge"

    # Conversions & SSA
    CAST = "cast"
    COPY = "copy"
    SELECT = "select"
    PHI = "phi"

    # Memory & Pointers
    ALLOCA = "alloca"
    LOAD = "load"
    STORE = "store"
    GEP = "gep"
    PTR_DIFF = "ptr_diff"
    MALLOC = "malloc"
    CALLOC = "calloc"
    REALLOC = "realloc"
    FREE = "free"
    MEMCPY = "memcpy"
    MEMSET = "memset"
    MEMMOVE = "memmove"

    # Control Flow & Calls
    BR = "br"
    COND_BR = "cond_br"
    SWITCH = "switch"
    CALL = "call"
    INDIRECT_CALL = "indirect_call"
    RET = "ret"
    UNREACHABLE = "unreachable"

    # Concurrency & Synchronization
    THREAD_SPAWN = "thread_spawn"
    THREAD_JOIN = "thread_join"
    THREAD_DETACH = "thread_detach"
    THREAD_EXIT = "thread_exit"
    MUTEX_INIT = "mutex_init"
    MUTEX_DESTROY = "mutex_destroy"
    MUTEX_LOCK = "mutex_lock"
    MUTEX_TRYLOCK = "mutex_trylock"
    MUTEX_UNLOCK = "mutex_unlock"
    RWLOCK_RDLOCK = "rwlock_rdlock"
    RWLOCK_WRLOCK = "rwlock_wrlock"
    RWLOCK_TRYRDLOCK = "rwlock_tryrdlock"
    RWLOCK_TRYWRLOCK = "rwlock_trywrlock"
    RWLOCK_UNLOCK = "rwlock_unlock"
    SEM_INIT = "sem_init"
    SEM_WAIT = "sem_wait"
    SEM_POST = "sem_post"
    SEM_DESTROY = "sem_destroy"
    COND_WAIT = "cond_wait"
    COND_SIGNAL = "cond_signal"
    COND_BROADCAST = "cond_broadcast"
    BARRIER_INIT = "barrier_init"
    BARRIER_WAIT = "barrier_wait"
    ATOMIC_LOAD = "atomic_load"
    ATOMIC_STORE = "atomic_store"
    ATOMIC_RMW = "atomic_rmw"
    ATOMIC_CAS = "atomic_cas"
    FENCE = "fence"
    ATOMIC_BEGIN = "atomic_begin"
    ATOMIC_END = "atomic_end"

    # Verification Intrinsics
    NONDET = "nondet"
    ASSUME = "assume"
    ASSERT = "assert"


class MemoryOrder(str, Enum):
    RELAXED = "relaxed"
    CONSUME = "consume"
    ACQUIRE = "acquire"
    RELEASE = "release"
    ACQ_REL = "acq_rel"
    SEQ_CST = "seq_cst"


class AtomicRMWOp(str, Enum):
    ADD = "add"
    SUB = "sub"
    AND = "and"
    OR = "or"
    XOR = "xor"
    XCHG = "xchg"


TERMINATOR_OPCODES = frozenset(
    {
        IROpcode.BR,
        IROpcode.COND_BR,
        IROpcode.SWITCH,
        IROpcode.RET,
        IROpcode.UNREACHABLE,
        IROpcode.THREAD_EXIT,
    }
)

MEMORY_ALLOC_OPCODES = frozenset(
    {IROpcode.ALLOCA, IROpcode.MALLOC, IROpcode.CALLOC, IROpcode.REALLOC}
)

LOCK_ACQUIRE_OPCODES = frozenset(
    {
        IROpcode.MUTEX_LOCK,
        IROpcode.MUTEX_TRYLOCK,
        IROpcode.RWLOCK_RDLOCK,
        IROpcode.RWLOCK_WRLOCK,
        IROpcode.RWLOCK_TRYRDLOCK,
        IROpcode.RWLOCK_TRYWRLOCK,
    }
)

LOCK_RELEASE_OPCODES = frozenset(
    {IROpcode.MUTEX_UNLOCK, IROpcode.RWLOCK_UNLOCK}
)

SIDE_EFFECT_OPCODES = frozenset(
    {
        IROpcode.ALLOCA,
        IROpcode.LOAD,
        IROpcode.STORE,
        IROpcode.MALLOC,
        IROpcode.CALLOC,
        IROpcode.REALLOC,
        IROpcode.FREE,
        IROpcode.MEMCPY,
        IROpcode.MEMSET,
        IROpcode.MEMMOVE,
        IROpcode.CALL,
        IROpcode.INDIRECT_CALL,
        IROpcode.THREAD_SPAWN,
        IROpcode.THREAD_JOIN,
        IROpcode.THREAD_DETACH,
        IROpcode.THREAD_EXIT,
        IROpcode.MUTEX_INIT,
        IROpcode.MUTEX_DESTROY,
        IROpcode.MUTEX_LOCK,
        IROpcode.MUTEX_TRYLOCK,
        IROpcode.MUTEX_UNLOCK,
        IROpcode.RWLOCK_RDLOCK,
        IROpcode.RWLOCK_WRLOCK,
        IROpcode.RWLOCK_TRYRDLOCK,
        IROpcode.RWLOCK_TRYWRLOCK,
        IROpcode.RWLOCK_UNLOCK,
        IROpcode.SEM_INIT,
        IROpcode.SEM_WAIT,
        IROpcode.SEM_POST,
        IROpcode.SEM_DESTROY,
        IROpcode.COND_WAIT,
        IROpcode.COND_SIGNAL,
        IROpcode.COND_BROADCAST,
        IROpcode.BARRIER_INIT,
        IROpcode.BARRIER_WAIT,
        IROpcode.ATOMIC_LOAD,
        IROpcode.ATOMIC_STORE,
        IROpcode.ATOMIC_RMW,
        IROpcode.ATOMIC_CAS,
        IROpcode.FENCE,
        IROpcode.ATOMIC_BEGIN,
        IROpcode.ATOMIC_END,
        IROpcode.NONDET,
        IROpcode.ASSUME,
        IROpcode.ASSERT,
    }
    | TERMINATOR_OPCODES
)


class IRValue:
    """Base class for all SSA values/operands."""

    ir_type: Type

    def format_ir(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.format_ir()


@dataclass(frozen=True)
class IRConst(IRValue):
    ir_type: Type
    value: Any  # int | float | bool | str | None (for NULL)
    is_null: bool = False

    def format_ir(self) -> str:
        if self.is_null:
            return "null"
        if isinstance(self.value, bool):
            return "true" if self.value else "false"
        if isinstance(self.value, str):
            escaped = self.value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            return f'c"{escaped}"'
        return str(self.value)


@dataclass(frozen=True)
class IRUndef(IRValue):
    ir_type: Type

    def format_ir(self) -> str:
        return "undef"


@dataclass(frozen=True)
class IRRegister(IRValue):
    name: str
    ir_type: Type
    version: int = 0
    source_name: str = ""

    @property
    def full_name(self) -> str:
        return f"%{self.name}.{self.version}" if self.version > 0 else f"%{self.name}"

    def format_ir(self) -> str:
        return self.full_name


@dataclass(frozen=True)
class IRGlobalRef(IRValue):
    name: str
    ir_type: Type  # Always pointer to global storage or function type

    def format_ir(self) -> str:
        return f"@{self.name}"


@dataclass(frozen=True)
class IRFunctionRef(IRValue):
    name: str
    ir_type: FunctionType

    def format_ir(self) -> str:
        return f"@{self.name}"


@dataclass
class IRGlobalVar:
    name: str
    value_type: Type
    initializer: Optional[Any] = None  # IRConst, nested list for arrays/structs, or None
    is_const: bool = False
    is_static: bool = False
    span: Optional[SourceSpan] = None


@dataclass
class IRInstruction:
    """Single SSA IR instruction inside a BasicBlock."""

    instr_id: int
    opcode: IROpcode
    result: Optional[IRRegister] = None
    operands: List[IRValue] = field(default_factory=list)
    # Phi incoming edges: list of (block_label, IRValue)
    phi_incoming: List[Tuple[str, IRValue]] = field(default_factory=list)
    # Branch/Switch targets by basic block label
    targets: List[str] = field(default_factory=list)
    switch_cases: List[Tuple[int, str]] = field(default_factory=list)
    # Structured metadata
    target_type: Optional[Type] = None
    callee_name: Optional[str] = None
    field_name: Optional[str] = None
    field_index: Optional[int] = None
    alloc_size_bytes: Optional[int] = None
    memory_order: MemoryOrder = MemoryOrder.SEQ_CST
    rmw_op: Optional[AtomicRMWOp] = None
    attrs: Dict[str, Any] = field(default_factory=dict)
    span: Optional[SourceSpan] = None

    @property
    def is_terminator(self) -> bool:
        return self.opcode in TERMINATOR_OPCODES

    @property
    def has_side_effects(self) -> bool:
        return self.opcode in SIDE_EFFECT_OPCODES

    def used_values(self) -> List[IRValue]:
        vals = list(self.operands)
        for _, v in self.phi_incoming:
            vals.append(v)
        return vals

    def used_registers(self) -> List[IRRegister]:
        return [v for v in self.used_values() if isinstance(v, IRRegister)]

    def replace_operand(self, old_reg: IRRegister, new_val: IRValue) -> int:
        count = 0
        for i, op in enumerate(self.operands):
            if op == old_reg:
                self.operands[i] = new_val
                count += 1
        for i, (blk, op) in enumerate(self.phi_incoming):
            if op == old_reg:
                self.phi_incoming[i] = (blk, new_val)
                count += 1
        return count

    def replace_target(self, old_lbl: str, new_lbl: str) -> None:
        self.targets = [new_lbl if t == old_lbl else t for t in self.targets]
        self.switch_cases = [
            (val, new_lbl if t == old_lbl else t) for val, t in self.switch_cases
        ]

    def format_ir(self) -> str:
        prefix = f"{self.result.full_name} = " if self.result is not None else ""
        ty = f"<{self.result.ir_type.format_c()}> " if self.result is not None else ""
        if self.opcode == IROpcode.PHI:
            pairs = ", ".join(f"[{blk}: {val.format_ir()}]" for blk, val in self.phi_incoming)
            return f"{prefix}phi {ty}{pairs}"
        if self.opcode == IROpcode.BR:
            tgt = self.targets[0] if self.targets else "?"
            return f"br label %{tgt}"
        if self.opcode == IROpcode.COND_BR:
            cond = self.operands[0].format_ir() if self.operands else "?"
            t_lbl = self.targets[0] if len(self.targets) > 0 else "?"
            f_lbl = self.targets[1] if len(self.targets) > 1 else "?"
            return f"cond_br {cond}, label %{t_lbl}, label %{f_lbl}"
        if self.opcode == IROpcode.SWITCH:
            cond = self.operands[0].format_ir() if self.operands else "?"
            d_lbl = self.targets[0] if self.targets else "?"
            cases = ", ".join(f"{v} -> %{lbl}" for v, lbl in self.switch_cases)
            return f"switch {cond}, default %{d_lbl} [{cases}]"
        if self.opcode == IROpcode.CALL:
            args = ", ".join(op.format_ir() for op in self.operands)
            return f"{prefix}call {ty}@{self.callee_name or '?'}({args})"
        if self.opcode == IROpcode.INDIRECT_CALL:
            fn = self.operands[0].format_ir() if self.operands else "?"
            args = ", ".join(op.format_ir() for op in self.operands[1:])
            return f"{prefix}indirect_call {ty}{fn}({args})"
        if self.opcode == IROpcode.GEP:
            base = self.operands[0].format_ir() if self.operands else "?"
            idxs = ", ".join(op.format_ir() for op in self.operands[1:])
            fld = f" field={self.field_name}" if self.field_name else ""
            return f"{prefix}gep {ty}{base}, [{idxs}]{fld}"
        if self.opcode in (IROpcode.ATOMIC_LOAD, IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_CAS, IROpcode.ATOMIC_RMW, IROpcode.FENCE):
            ops = ", ".join(op.format_ir() for op in self.operands)
            rmw = f" op={self.rmw_op.value}" if self.rmw_op else ""
            return f"{prefix}{self.opcode.value} {ty}{ops} [{self.memory_order.value}]{rmw}".strip()
        ops = ", ".join(op.format_ir() for op in self.operands)
        extra = ""
        if self.target_type is not None and self.opcode in (IROpcode.CAST, IROpcode.ALLOCA):
            extra = f" : {self.target_type.format_c()}"
        return f"{prefix}{self.opcode.value} {ty}{ops}{extra}".strip()


@dataclass
class BasicBlock:
    """Basic block within an IRFunction."""

    label: str
    instructions: List[IRInstruction] = field(default_factory=list)
    predecessors: List[str] = field(default_factory=list)
    successors: List[str] = field(default_factory=list)

    def append(self, instr: IRInstruction) -> IRInstruction:
        self.instructions.append(instr)
        return instr

    def insert_before_terminator(self, instr: IRInstruction) -> IRInstruction:
        if self.instructions and self.instructions[-1].is_terminator:
            self.instructions.insert(len(self.instructions) - 1, instr)
        else:
            self.instructions.append(instr)
        return instr

    def insert_phi(self, phi_instr: IRInstruction) -> IRInstruction:
        idx = 0
        while idx < len(self.instructions) and self.instructions[idx].opcode == IROpcode.PHI:
            idx += 1
        self.instructions.insert(idx, phi_instr)
        return phi_instr

    @property
    def phis(self) -> List[IRInstruction]:
        return [i for i in self.instructions if i.opcode == IROpcode.PHI]

    @property
    def non_phis(self) -> List[IRInstruction]:
        return [i for i in self.instructions if i.opcode != IROpcode.PHI]

    @property
    def terminator(self) -> Optional[IRInstruction]:
        if self.instructions and self.instructions[-1].is_terminator:
            return self.instructions[-1]
        return None

    @property
    def is_terminated(self) -> bool:
        return self.terminator is not None


@dataclass
class IRParameter:
    name: str
    ir_type: Type
    register: IRRegister


@dataclass
class IRFunction:
    """Single compiled function in SSA IR form."""

    name: str
    return_type: Type
    parameters: List[IRParameter] = field(default_factory=list)
    blocks: Dict[str, BasicBlock] = field(default_factory=dict)
    block_order: List[str] = field(default_factory=list)
    entry_block: str = "entry"
    is_declaration: bool = False
    is_variadic: bool = False
    is_thread_entry: bool = False
    span: Optional[SourceSpan] = None
    _next_instr_id: int = 1
    _next_reg_id: int = 1

    def new_instr_id(self) -> int:
        val = self._next_instr_id
        self._next_instr_id += 1
        return val

    def new_register(self, ir_type: Type, hint: str = "t", source_name: str = "") -> IRRegister:
        idx = self._next_reg_id
        self._next_reg_id += 1
        return IRRegister(name=f"{hint}{idx}", ir_type=ir_type, version=0, source_name=source_name)

    def create_block(self, label: str) -> BasicBlock:
        unique = label
        suffix = 1
        while unique in self.blocks:
            unique = f"{label}_{suffix}"
            suffix += 1
        blk = BasicBlock(label=unique)
        self.blocks[unique] = blk
        self.block_order.append(unique)
        return blk

    def get_block(self, label: str) -> Optional[BasicBlock]:
        return self.blocks.get(label)

    def rebuild_cfg_edges(self) -> None:
        for blk in self.blocks.values():
            blk.predecessors.clear()
            blk.successors.clear()
        for label in self.block_order:
            blk = self.blocks[label]
            term = blk.terminator
            if term is None:
                continue
            targets: List[str] = []
            for t in term.targets:
                if t in self.blocks and t not in targets:
                    targets.append(t)
            for _, t in term.switch_cases:
                if t in self.blocks and t not in targets:
                    targets.append(t)
            for t in targets:
                blk.successors.append(t)
                self.blocks[t].predecessors.append(label)

    def to_cfg_graph(self) -> DirectedGraph[str, str]:
        self.rebuild_cfg_edges()
        g: DirectedGraph[str, str] = DirectedGraph()
        for label in self.block_order:
            g.add_node(label)
        for label in self.block_order:
            for succ in self.blocks[label].successors:
                g.add_edge(label, succ, "cfg")
        return g

    def dominator_tree(self) -> DominatorTree[str]:
        g = self.to_cfg_graph()
        return DominatorTree(g, self.entry_block)

    def all_instructions(self) -> List[Tuple[str, IRInstruction]]:
        res: List[Tuple[str, IRInstruction]] = []
        for lbl in self.block_order:
            blk = self.blocks[lbl]
            for ins in blk.instructions:
                res.append((lbl, ins))
        return res

    def def_map(self) -> Dict[IRRegister, Tuple[str, IRInstruction]]:
        defs: Dict[IRRegister, Tuple[str, IRInstruction]] = {}
        for lbl in self.block_order:
            for ins in self.blocks[lbl].instructions:
                if ins.result is not None:
                    defs[ins.result] = (lbl, ins)
        return defs

    def remove_block(self, label: str) -> None:
        if label in self.blocks:
            del self.blocks[label]
        if label in self.block_order:
            self.block_order.remove(label)
        for blk in self.blocks.values():
            for phi in blk.phis:
                phi.phi_incoming = [(b, v) for b, v in phi.phi_incoming if b != label]
        self.rebuild_cfg_edges()


@dataclass
class IRModule:
    """Top-level compilation unit in Custom SSA IR form."""

    name: str
    type_registry: TypeRegistry = field(default_factory=TypeRegistry)
    globals: Dict[str, IRGlobalVar] = field(default_factory=dict)
    functions: Dict[str, IRFunction] = field(default_factory=dict)
    function_order: List[str] = field(default_factory=list)
    call_graph: DirectedGraph[str, str] = field(default_factory=DirectedGraph)
    thread_spawns: List[Tuple[str, str, Optional[SourceSpan]]] = field(default_factory=list)

    def add_global(self, gvar: IRGlobalVar) -> None:
        self.globals[gvar.name] = gvar

    def add_function(self, func: IRFunction) -> None:
        self.functions[func.name] = func
        if func.name not in self.function_order:
            self.function_order.append(func.name)

    def get_function(self, name: str) -> Optional[IRFunction]:
        return self.functions.get(name)

    def defined_functions(self) -> List[IRFunction]:
        return [
            self.functions[n]
            for n in self.function_order
            if n in self.functions and not self.functions[n].is_declaration
        ]

    def rebuild_call_graph(self) -> DirectedGraph[str, str]:
        g: DirectedGraph[str, str] = DirectedGraph()
        self.thread_spawns.clear()
        for fn in self.function_order:
            g.add_node(fn)
        for fn_name in self.function_order:
            fn = self.functions[fn_name]
            if fn.is_declaration:
                continue
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.CALL and ins.callee_name:
                    g.add_edge(fn_name, ins.callee_name, "call")
                elif ins.opcode == IROpcode.THREAD_SPAWN:
                    entry_fn = ins.callee_name
                    if not entry_fn and len(ins.operands) >= 3 and isinstance(ins.operands[2], IRFunctionRef):
                        entry_fn = ins.operands[2].name
                    if entry_fn:
                        g.add_edge(fn_name, entry_fn, "spawn")
                        self.thread_spawns.append((fn_name, entry_fn, ins.span))
                        if entry_fn in self.functions:
                            self.functions[entry_fn].is_thread_entry = True
        self.call_graph = g
        return g


class IRPrinter:
    """Formats an IRModule or IRFunction into readable SSA assembly text."""

    @staticmethod
    def print_module(module: IRModule) -> str:
        lines: List[str] = [f"; MemConVerify Custom SSA IR Module: {module.name}", ""]
        for st_name, st in sorted(module.type_registry.structs.items()):
            if st.is_complete:
                flds = ", ".join(f"{f.name}: {f.field_type.format_c()} @{f.offset_bytes}" for f in st.fields)
                lines.append(f"type struct {st_name} = {{ {flds} }}")
        if module.globals:
            lines.append("")
        for g_name, gvar in module.globals.items():
            qual = "const " if gvar.is_const else ""
            init_str = f" = {gvar.initializer.format_ir()}" if isinstance(gvar.initializer, IRValue) else ""
            lines.append(f"global {qual}@{g_name} : {gvar.value_type.format_c()}{init_str}")
        for fn_name in module.function_order:
            fn = module.functions[fn_name]
            lines.append("")
            lines.append(IRPrinter.print_function(fn))
        return "\n".join(lines)

    @staticmethod
    def print_function(fn: IRFunction) -> str:
        params = ", ".join(f"{p.register.format_ir()}: {p.ir_type.format_c()}" for p in fn.parameters)
        if fn.is_variadic:
            params = f"{params}, ..." if params else "..."
        tag = " [thread_entry]" if fn.is_thread_entry else ""
        if fn.is_declaration:
            return f"declare {fn.return_type.format_c()} @{fn.name}({params}){tag}"
        lines = [f"define {fn.return_type.format_c()} @{fn.name}({params}){tag} {{"]
        for lbl in fn.block_order:
            blk = fn.blocks[lbl]
            preds = ", ".join(f"%{p}" for p in blk.predecessors)
            pred_comment = f" ; preds: {preds}" if preds else ""
            lines.append(f"{lbl}:{pred_comment}")
            for ins in blk.instructions:
                lines.append(f"  {ins.format_ir()}")
        lines.append("}")
        return "\n".join(lines)


class IRVerifier:
    """Validates SSA invariants, CFG integrity, phi predecessors, and dominance."""

    @staticmethod
    def verify_module(module: IRModule) -> List[str]:
        errors: List[str] = []
        for fn_name in module.function_order:
            fn = module.functions[fn_name]
            if not fn.is_declaration:
                errors.extend(IRVerifier.verify_function(fn))
        return errors

    @staticmethod
    def verify_function(fn: IRFunction) -> List[str]:
        errors: List[str] = []
        if fn.entry_block not in fn.blocks:
            errors.append(f"{fn.name}: missing entry block '{fn.entry_block}'")
            return errors

        fn.rebuild_cfg_edges()
        dom = fn.dominator_tree()
        defined_regs: Set[IRRegister] = {p.register for p in fn.parameters}

        # Collect definitions & check uniqueness
        def_block: Dict[IRRegister, str] = {p.register: fn.entry_block for p in fn.parameters}
        def_index: Dict[IRRegister, int] = {p.register: -1 for p in fn.parameters}
        for lbl in fn.block_order:
            blk = fn.blocks[lbl]
            if not blk.instructions:
                errors.append(f"{fn.name}.{lbl}: empty basic block without terminator")
                continue
            saw_non_phi = False
            for idx, ins in enumerate(blk.instructions):
                if ins.opcode == IROpcode.PHI:
                    if saw_non_phi:
                        errors.append(f"{fn.name}.{lbl}: phi instruction after non-phi instruction")
                else:
                    saw_non_phi = True
                if idx < len(blk.instructions) - 1 and ins.is_terminator:
                    errors.append(f"{fn.name}.{lbl}: terminator '{ins.opcode.value}' in middle of block")
                if ins.result is not None:
                    if ins.result in defined_regs:
                        errors.append(f"{fn.name}.{lbl}: duplicate SSA definition of {ins.result.full_name}")
                    defined_regs.add(ins.result)
                    def_block[ins.result] = lbl
                    def_index[ins.result] = idx
            if not blk.is_terminated:
                errors.append(f"{fn.name}.{lbl}: block does not end with a terminator")

        # Validate targets & phi predecessors & SSA dominance
        for lbl in fn.block_order:
            if lbl not in dom.rpo_num:
                continue  # Dead unreachable blocks may fail dominance until pruned
            blk = fn.blocks[lbl]
            pred_set = set(blk.predecessors)
            for idx, ins in enumerate(blk.instructions):
                for tgt in ins.targets:
                    if tgt not in fn.blocks:
                        errors.append(f"{fn.name}.{lbl}: branch to unknown block '{tgt}'")
                for _, tgt in ins.switch_cases:
                    if tgt not in fn.blocks:
                        errors.append(f"{fn.name}.{lbl}: switch to unknown block '{tgt}'")
                if ins.opcode == IROpcode.PHI:
                    inc_blocks = {b for b, _ in ins.phi_incoming}
                    if inc_blocks != pred_set:
                        errors.append(
                            f"{fn.name}.{lbl}: phi incoming blocks {sorted(inc_blocks)} != preds {sorted(pred_set)}"
                        )
                    for inc_blk, inc_val in ins.phi_incoming:
                        if isinstance(inc_val, IRRegister):
                            if inc_val not in def_block:
                                errors.append(f"{fn.name}.{lbl}: phi uses undefined {inc_val.full_name}")
                            elif inc_blk in dom.rpo_num and not dom.dominates(def_block[inc_val], inc_blk):
                                errors.append(
                                    f"{fn.name}.{lbl}: phi value {inc_val.full_name} from {def_block[inc_val]} "
                                    f"does not dominate incoming edge {inc_blk}"
                                )
                else:
                    for op in ins.used_registers():
                        if op not in def_block:
                            errors.append(f"{fn.name}.{lbl}: instruction uses undefined {op.full_name}")
                        else:
                            db = def_block[op]
                            if db == lbl:
                                if def_index[op] >= idx:
                                    errors.append(
                                        f"{fn.name}.{lbl}: register {op.full_name} used before definition in block"
                                    )
                            elif not dom.dominates(db, lbl):
                                errors.append(
                                    f"{fn.name}.{lbl}: definition of {op.full_name} in {db} does not dominate {lbl}"
                                )
        return errors
