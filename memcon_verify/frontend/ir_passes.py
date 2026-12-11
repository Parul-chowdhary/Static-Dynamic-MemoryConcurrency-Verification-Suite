"""Custom SSA IR Optimization & Canonicalization Passes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .ir import (
    BasicBlock,
    IRConst,
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRUndef,
    IRValue,
)


@dataclass
class NaturalLoop:
    header: str
    latches: Set[str] = field(default_factory=set)
    body: Set[str] = field(default_factory=set)
    exits: Set[str] = field(default_factory=set)


class LoopInfoPass:
    """Identifies natural loops via dominator backedges."""

    @staticmethod
    def analyze_function(fn: IRFunction) -> List[NaturalLoop]:
        fn.rebuild_cfg_edges()
        dom = fn.dominator_tree()
        loops_by_header: Dict[str, NaturalLoop] = {}

        for u in fn.block_order:
            if u not in dom.rpo_num:
                continue
            blk = fn.blocks[u]
            for h in blk.successors:
                if dom.dominates(h, u):
                    loop = loops_by_header.get(h)
                    if loop is None:
                        loop = NaturalLoop(header=h, body={h})
                        loops_by_header[h] = loop
                    loop.latches.add(u)
                    # Reverse DFS from latch u to header h
                    work = [u]
                    while work:
                        cur = work.pop()
                        if cur not in loop.body:
                            loop.body.add(cur)
                            for pred in fn.blocks[cur].predecessors:
                                if pred not in loop.body:
                                    work.append(pred)

        for loop in loops_by_header.values():
            for b in loop.body:
                for succ in fn.blocks[b].successors:
                    if succ not in loop.body:
                        loop.exits.add(succ)

        return list(loops_by_header.values())


class UnreachableBlockElimPass:
    """Removes unreachable basic blocks and cleans PHI incoming lists."""

    @staticmethod
    def run(fn: IRFunction) -> bool:
        cfg = fn.to_cfg_graph()
        reachable = cfg.reachable_from(fn.entry_block)
        dead = [lbl for lbl in fn.block_order if lbl not in reachable]
        for lbl in dead:
            fn.remove_block(lbl)
        return bool(dead)


class CopyPropagationPass:
    """Eliminates COPY instructions and single-value/trivial PHI nodes."""

    @staticmethod
    def run(fn: IRFunction) -> bool:
        changed = False
        replacements: Dict[IRRegister, IRValue] = {}
        for lbl in fn.block_order:
            for ins in fn.blocks[lbl].instructions:
                if ins.opcode == IROpcode.COPY and ins.result is not None and ins.operands:
                    replacements[ins.result] = ins.operands[0]
                elif ins.opcode == IROpcode.PHI and ins.result is not None:
                    non_self = [
                        v
                        for _, v in ins.phi_incoming
                        if v != ins.result and not isinstance(v, IRUndef)
                    ]
                    unique_vals: List[IRValue] = []
                    for v in non_self:
                        if v not in unique_vals:
                            unique_vals.append(v)
                    if len(unique_vals) == 1:
                        replacements[ins.result] = unique_vals[0]

        if not replacements:
            return False

        # Resolve transitive replacement chains
        def resolve(v: IRValue) -> IRValue:
            seen: Set[IRRegister] = set()
            while isinstance(v, IRRegister) and v in replacements and v not in seen:
                seen.add(v)
                v = replacements[v]
            return v

        resolved = {k: resolve(v) for k, v in replacements.items()}
        for lbl in fn.block_order:
            blk = fn.blocks[lbl]
            kept: List[IRInstruction] = []
            for ins in blk.instructions:
                if ins.result in resolved:
                    changed = True
                    continue
                for old_r, new_v in resolved.items():
                    if ins.replace_operand(old_r, new_v) > 0:
                        changed = True
                kept.append(ins)
            blk.instructions = kept
        return changed


class SCCPPass:
    """Sparse Conditional Constant Propagation (Wegman-Zadeck style)."""

    _BOT = object()
    _TOP = object()

    @classmethod
    def run(cls, fn: IRFunction) -> bool:
        fn.rebuild_cfg_edges()
        lat: Dict[IRRegister, Any] = {}
        exec_edges: Set[Tuple[str, str]] = set()
        reachable_blocks: Set[str] = {fn.entry_block}

        cfg_work: deque[Tuple[str, str]] = deque()
        ssa_work: deque[IRRegister] = deque()

        def val_of(v: IRValue) -> Any:
            if isinstance(v, IRConst):
                return None if v.is_null else v.value
            if isinstance(v, IRUndef):
                return cls._TOP
            if isinstance(v, IRRegister):
                return lat.get(v, cls._TOP)
            return cls._BOT

        def meet(a: Any, b: Any) -> Any:
            if a is cls._TOP:
                return b
            if b is cls._TOP:
                return a
            if a is cls._BOT or b is cls._BOT:
                return cls._BOT
            return a if a == b and type(a) is type(b) else cls._BOT

        # Build use map for fast SSA propagation
        uses: Dict[IRRegister, List[Tuple[str, IRInstruction]]] = {}
        for lbl in fn.block_order:
            for ins in fn.blocks[lbl].instructions:
                for ur in ins.used_registers():
                    uses.setdefault(ur, []).append((lbl, ins))
        for p in fn.parameters:
            lat[p.register] = cls._BOT

        def eval_instr(lbl: str, ins: IRInstruction) -> None:
            if ins.opcode == IROpcode.PHI:
                res_val = cls._TOP
                for pred_lbl, v in ins.phi_incoming:
                    if (pred_lbl, lbl) in exec_edges:
                        res_val = meet(res_val, val_of(v))
                if ins.result is not None:
                    prev = lat.get(ins.result, cls._TOP)
                    if res_val != prev:
                        lat[ins.result] = res_val
                        ssa_work.append(ins.result)
                return

            if ins.opcode == IROpcode.BR and ins.targets:
                edge = (lbl, ins.targets[0])
                if edge not in exec_edges:
                    cfg_work.append(edge)
                return

            if ins.opcode == IROpcode.COND_BR and len(ins.targets) >= 2 and ins.operands:
                cv = val_of(ins.operands[0])
                if cv is cls._TOP:
                    return
                if cv is cls._BOT:
                    for t in ins.targets[:2]:
                        if (lbl, t) not in exec_edges:
                            cfg_work.append((lbl, t))
                else:
                    t = ins.targets[0] if bool(cv) else ins.targets[1]
                    if (lbl, t) not in exec_edges:
                        cfg_work.append((lbl, t))
                return

            if ins.opcode == IROpcode.SWITCH and ins.targets and ins.operands:
                cv = val_of(ins.operands[0])
                if cv is cls._TOP:
                    return
                if isinstance(cv, int):
                    matched = False
                    for case_v, t in ins.switch_cases:
                        if case_v == cv:
                            matched = True
                            if (lbl, t) not in exec_edges:
                                cfg_work.append((lbl, t))
                    if not matched and (lbl, ins.targets[0]) not in exec_edges:
                        cfg_work.append((lbl, ins.targets[0]))
                else:
                    for _, t in ins.switch_cases:
                        if (lbl, t) not in exec_edges:
                            cfg_work.append((lbl, t))
                    if (lbl, ins.targets[0]) not in exec_edges:
                        cfg_work.append((lbl, ins.targets[0]))
                return

            if ins.result is None:
                return

            folded = cls._fold_pure(ins, val_of)
            prev = lat.get(ins.result, cls._TOP)
            if folded != prev:
                lat[ins.result] = folded
                ssa_work.append(ins.result)

        # Seed entry block
        for ins in fn.blocks[fn.entry_block].instructions:
            eval_instr(fn.entry_block, ins)

        while cfg_work or ssa_work:
            while cfg_work:
                edge = cfg_work.popleft()
                if edge in exec_edges:
                    continue
                exec_edges.add(edge)
                dst = edge[1]
                first_visit = dst not in reachable_blocks
                reachable_blocks.add(dst)
                for ins in fn.blocks[dst].instructions:
                    if first_visit or ins.opcode == IROpcode.PHI:
                        eval_instr(dst, ins)
            while ssa_work:
                reg = ssa_work.popleft()
                for use_lbl, use_ins in uses.get(reg, ()):
                    if use_lbl in reachable_blocks:
                        eval_instr(use_lbl, use_ins)

        # Materialize discovered constants & fold constant branches
        changed = False
        const_regs: Dict[IRRegister, IRConst] = {}
        for reg, v in lat.items():
            if v is not cls._TOP and v is not cls._BOT and v is not None:
                const_regs[reg] = IRConst(reg.ir_type, v)

        for lbl in list(fn.block_order):
            blk = fn.blocks[lbl]
            new_insns: List[IRInstruction] = []
            for ins in blk.instructions:
                if ins.result in const_regs:
                    changed = True
                    continue
                for r, c in const_regs.items():
                    if ins.replace_operand(r, c) > 0:
                        changed = True
                if ins.opcode == IROpcode.COND_BR and ins.operands and isinstance(ins.operands[0], IRConst):
                    cond_val = bool(ins.operands[0].value) and not ins.operands[0].is_null
                    chosen = ins.targets[0] if cond_val else ins.targets[1]
                    ins.opcode = IROpcode.BR
                    ins.operands = []
                    ins.targets = [chosen]
                    changed = True
                new_insns.append(ins)
            blk.instructions = new_insns

        if UnreachableBlockElimPass.run(fn):
            changed = True
        fn.rebuild_cfg_edges()
        return changed

    @classmethod
    def _fold_pure(cls, ins: IRInstruction, val_of: Any) -> Any:
        op = ins.opcode
        if op == IROpcode.COPY and ins.operands:
            return val_of(ins.operands[0])
        if op == IROpcode.CAST and ins.operands:
            v = val_of(ins.operands[0])
            if v is cls._TOP or v is cls._BOT or v is None:
                return v
            if ins.target_type and ins.target_type.kind.value == "bool":
                return bool(v)
            if isinstance(v, (int, bool)) and ins.target_type and ins.target_type.is_integer():
                return int(v)
            return cls._BOT
        if op in (IROpcode.NEG, IROpcode.NOT, IROpcode.LNOT) and ins.operands:
            v = val_of(ins.operands[0])
            if v is cls._TOP or v is cls._BOT:
                return v
            if not isinstance(v, (int, bool)):
                return cls._BOT
            if op == IROpcode.NEG:
                return -int(v)
            if op == IROpcode.NOT:
                return ~int(v)
            return not bool(v)

        if len(ins.operands) == 2:
            a = val_of(ins.operands[0])
            b = val_of(ins.operands[1])
            if a is cls._TOP or b is cls._TOP:
                return cls._TOP
            if a is cls._BOT or b is cls._BOT or not isinstance(a, (int, bool)) or not isinstance(b, (int, bool)):
                return cls._BOT
            ia, ib = int(a), int(b)
            bin_ops = {
                IROpcode.ADD: lambda x, y: x + y,
                IROpcode.SUB: lambda x, y: x - y,
                IROpcode.MUL: lambda x, y: x * y,
                IROpcode.AND: lambda x, y: x & y,
                IROpcode.OR: lambda x, y: x | y,
                IROpcode.XOR: lambda x, y: x ^ y,
                IROpcode.CMP_EQ: lambda x, y: x == y,
                IROpcode.CMP_NE: lambda x, y: x != y,
                IROpcode.CMP_SLT: lambda x, y: x < y,
                IROpcode.CMP_SLE: lambda x, y: x <= y,
                IROpcode.CMP_SGT: lambda x, y: x > y,
                IROpcode.CMP_SGE: lambda x, y: x >= y,
                IROpcode.CMP_ULT: lambda x, y: (x & 0xFFFFFFFFFFFFFFFF) < (y & 0xFFFFFFFFFFFFFFFF),
                IROpcode.CMP_ULE: lambda x, y: (x & 0xFFFFFFFFFFFFFFFF) <= (y & 0xFFFFFFFFFFFFFFFF),
                IROpcode.CMP_UGT: lambda x, y: (x & 0xFFFFFFFFFFFFFFFF) > (y & 0xFFFFFFFFFFFFFFFF),
                IROpcode.CMP_UGE: lambda x, y: (x & 0xFFFFFFFFFFFFFFFF) >= (y & 0xFFFFFFFFFFFFFFFF),
            }
            if op in bin_ops:
                return bin_ops[op](ia, ib)
            if op == IROpcode.SHL and 0 <= ib < 64:
                return ia << ib
            if op == IROpcode.ASHR and 0 <= ib < 64:
                return ia >> ib
            if op in (IROpcode.SDIV, IROpcode.UDIV) and ib != 0:
                return int(ia / ib)
            if op in (IROpcode.SREM, IROpcode.UREM) and ib != 0:
                return ia % ib
        return cls._BOT


class GVNPass:
    """Dominator-scoped Global Value Numbering / Common Subexpression Elimination."""

    _PURE_OPS = frozenset(
        {
            IROpcode.ADD,
            IROpcode.SUB,
            IROpcode.MUL,
            IROpcode.AND,
            IROpcode.OR,
            IROpcode.XOR,
            IROpcode.SHL,
            IROpcode.LSHR,
            IROpcode.ASHR,
            IROpcode.NEG,
            IROpcode.NOT,
            IROpcode.LNOT,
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
            IROpcode.GEP,
        }
    )
    _COMMUTATIVE = frozenset(
        {IROpcode.ADD, IROpcode.MUL, IROpcode.AND, IROpcode.OR, IROpcode.XOR, IROpcode.CMP_EQ, IROpcode.CMP_NE}
    )

    @classmethod
    def run(cls, fn: IRFunction) -> bool:
        fn.rebuild_cfg_edges()
        dom = fn.dominator_tree()
        changed = False
        scoped_exprs: List[Dict[Tuple[Any, ...], IRRegister]] = []
        replacements: Dict[IRRegister, IRRegister] = {}

        def key_for(ins: IRInstruction) -> Optional[Tuple[Any, ...]]:
            if ins.opcode not in cls._PURE_OPS or ins.result is None:
                return None
            op_keys: List[Any] = []
            for o in ins.operands:
                if isinstance(o, IRRegister):
                    o_r = replacements.get(o, o)
                    op_keys.append(("reg", o_r.full_name))
                elif isinstance(o, IRConst):
                    op_keys.append(("const", o.is_null, type(o.value).__name__, o.value))
                else:
                    return None
            if ins.opcode in cls._COMMUTATIVE and len(op_keys) == 2 and str(op_keys[0]) > str(op_keys[1]):
                op_keys.reverse()
            return (ins.opcode, ins.result.ir_type.format_c(), tuple(op_keys), ins.field_name)

        def lookup(k: Tuple[Any, ...]) -> Optional[IRRegister]:
            for table in reversed(scoped_exprs):
                if k in table:
                    return table[k]
            return None

        def visit(blk_lbl: str) -> None:
            nonlocal changed
            scoped_exprs.append({})
            blk = fn.blocks[blk_lbl]
            kept: List[IRInstruction] = []
            for ins in blk.instructions:
                for old_r, new_r in list(replacements.items()):
                    if ins.replace_operand(old_r, new_r) > 0:
                        changed = True
                k = key_for(ins)
                if k is not None and ins.result is not None:
                    existing = lookup(k)
                    if existing is not None:
                        replacements[ins.result] = existing
                        changed = True
                        continue
                    scoped_exprs[-1][k] = ins.result
                kept.append(ins)
            blk.instructions = kept
            for child in dom.children.get(blk_lbl, ()):
                visit(child)
            scoped_exprs.pop()

        if fn.entry_block in dom.rpo_num:
            visit(fn.entry_block)
        return changed


class DeadCodeElimPass:
    """Iterative SSA dead code elimination preserving all side-effecting instructions."""

    @staticmethod
    def run(fn: IRFunction) -> bool:
        changed = False
        while True:
            used: Set[IRRegister] = set()
            for lbl in fn.block_order:
                for ins in fn.blocks[lbl].instructions:
                    for reg in ins.used_registers():
                        used.add(reg)
            removed_any = False
            for lbl in fn.block_order:
                blk = fn.blocks[lbl]
                kept: List[IRInstruction] = []
                for ins in blk.instructions:
                    if not ins.has_side_effects and ins.result is not None and ins.result not in used:
                        removed_any = True
                        changed = True
                        continue
                    kept.append(ins)
                blk.instructions = kept
            if not removed_any:
                break
        return changed


class PassManager:
    """Runs ordered IR canonicalization and optimization passes across an IRModule."""

    @staticmethod
    def run_default_pipeline(module: IRModule) -> Dict[str, int]:
        stats = {"functions_optimized": 0, "passes_changed": 0}
        for fn in module.defined_functions():
            stats["functions_optimized"] += 1
            for _ in range(3):
                c1 = UnreachableBlockElimPass.run(fn)
                c2 = CopyPropagationPass.run(fn)
                c3 = SCCPPass.run(fn)
                c4 = GVNPass.run(fn)
                c5 = DeadCodeElimPass.run(fn)
                if c1 or c2 or c3 or c4 or c5:
                    stats["passes_changed"] += 1
                else:
                    break
            fn.rebuild_cfg_edges()
        module.rebuild_call_graph()
        return stats
