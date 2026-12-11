"""Textual Parser for MemConVerify Custom SSA IR (round-trip IR serialization)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..core.types import PointerType, Type, TypeRegistry
from .ir import (
    AtomicRMWOp,
    BasicBlock,
    IRConst,
    IRFunction,
    IRGlobalRef,
    IRGlobalVar,
    IRInstruction,
    IRModule,
    IROpcode,
    IRParameter,
    IRRegister,
    IRUndef,
    IRValue,
    MemoryOrder,
)


class IRParseError(ValueError):
    """Raised when textual SSA IR cannot be parsed."""


class IRTextParser:
    """Parses IRPrinter-formatted textual SSA IR back into an IRModule."""

    _REG_RE = re.compile(r"^%([A-Za-z_.$0-9]+)$")

    def __init__(self, module_name: str = "parsed_ir") -> None:
        self.types = TypeRegistry()
        self.module = IRModule(name=module_name, type_registry=self.types)

    def parse(self, text: str) -> IRModule:
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            raw = lines[i].split(";", 1)[0].strip()
            i += 1
            if not raw:
                continue
            if raw.startswith("global "):
                self._parse_global(raw)
            elif raw.startswith("declare "):
                self._parse_func_header(raw, is_decl=True)
            elif raw.startswith("define "):
                fn = self._parse_func_header(raw, is_decl=False)
                body_lines: List[str] = []
                while i < len(lines):
                    cur = lines[i].split(";", 1)[0].strip()
                    i += 1
                    if cur == "}":
                        break
                    if cur:
                        body_lines.append(cur)
                self._parse_function_body(fn, body_lines)
        self.module.rebuild_call_graph()
        return self.module

    def _parse_type(self, type_str: str) -> Type:
        s = type_str.strip()
        if s.endswith("*"):
            return PointerType(self._parse_type(s[:-1]))
        resolved = self.types.resolve_typedef(s)
        if resolved is not None:
            return resolved
        if s == "int":
            return self.types.i32_t
        if s == "long":
            return self.types.i64_t
        if s == "unsigned int":
            return self.types.u32_t
        if s == "unsigned long":
            return self.types.u64_t
        if s == "short":
            return self.types.i16_t
        if s == "float":
            return self.types.f32_t
        if s == "double":
            return self.types.f64_t
        if s.startswith("struct "):
            return self.types.get_or_create_struct(s[7:].strip())
        return self.types.i32_t

    def _parse_global(self, line: str) -> None:
        m = re.match(r"global\s+(const\s+)?@([A-Za-z_.$0-9]+)\s*:\s*(.+)$", line)
        if not m:
            raise IRParseError(f"Malformed global line: {line}")
        is_const = bool(m.group(1))
        name = m.group(2)
        rest = m.group(3)
        init_val: Optional[IRConst] = None
        if "=" in rest:
            tpart, ipart = rest.split("=", 1)
            vt = self._parse_type(tpart)
            parsed = self._parse_value(ipart.strip(), vt, {})
            if isinstance(parsed, IRConst):
                init_val = parsed
        else:
            vt = self._parse_type(rest)
        self.module.add_global(IRGlobalVar(name=name, value_type=vt, initializer=init_val, is_const=is_const))

    def _parse_func_header(self, line: str, is_decl: bool) -> IRFunction:
        m = re.match(
            r"(?:declare|define)\s+(.+?)\s+@([A-Za-z_.$0-9]+)\((.*)\)\s*(\[thread_entry\])?\s*\{?$",
            line,
        )
        if not m:
            raise IRParseError(f"Malformed function header: {line}")
        ret_t = self._parse_type(m.group(1))
        fname = m.group(2)
        param_str = m.group(3).strip()
        is_thread = bool(m.group(4))
        fn = IRFunction(
            name=fname,
            return_type=ret_t,
            is_declaration=is_decl,
            is_thread_entry=is_thread,
        )
        if param_str:
            for part in param_str.split(","):
                ps = part.strip()
                if ps == "...":
                    fn.is_variadic = True
                    continue
                if ":" in ps:
                    rname, rtype = ps.split(":", 1)
                    pt = self._parse_type(rtype)
                    clean_r = rname.strip().lstrip("%")
                    reg = IRRegister(name=clean_r, ir_type=pt)
                    fn.parameters.append(IRParameter(name=clean_r, ir_type=pt, register=reg))
        self.module.add_function(fn)
        return fn

    def _parse_function_body(self, fn: IRFunction, body_lines: List[str]) -> None:
        reg_env: Dict[str, IRRegister] = {p.register.full_name: p.register for p in fn.parameters}
        cur_blk: Optional[BasicBlock] = None

        # Pre-register defined registers for forward phi uses
        for ln in body_lines:
            if not ln.endswith(":") and " = " in ln:
                lhs, rhs = ln.split(" = ", 1)
                lhs = lhs.strip()
                ty = self.types.i32_t
                tm = re.search(r"<([^>]+)>", rhs)
                if tm:
                    ty = self._parse_type(tm.group(1))
                clean = lhs.lstrip("%")
                reg_env[lhs] = IRRegister(name=clean, ir_type=ty)

        for ln in body_lines:
            if ln.endswith(":"):
                lbl = ln[:-1].strip()
                cur_blk = fn.create_block(lbl)
                if len(fn.block_order) == 1:
                    fn.entry_block = lbl
                continue
            if cur_blk is None:
                cur_blk = fn.create_block("entry")
                fn.entry_block = "entry"
            ins = self._parse_instruction(fn, ln, reg_env)
            cur_blk.append(ins)
        fn.rebuild_cfg_edges()

    def _parse_instruction(
        self, fn: IRFunction, line: str, reg_env: Dict[str, IRRegister]
    ) -> IRInstruction:
        res_reg: Optional[IRRegister] = None
        rhs = line
        if " = " in line:
            lhs, rhs = line.split(" = ", 1)
            lhs = lhs.strip()
            res_reg = reg_env.get(lhs) or IRRegister(name=lhs.lstrip("%"), ir_type=self.types.i32_t)

        # Extract optional <Type>
        res_type: Optional[Type] = res_reg.ir_type if res_reg else None
        tm = re.match(r"^([a-z_]+)\s+<([^>]+)>\s*(.*)$", rhs)
        if tm:
            op_str, type_str, rest = tm.group(1), tm.group(2), tm.group(3)
            res_type = self._parse_type(type_str)
            if res_reg is not None:
                res_reg = IRRegister(name=res_reg.name, ir_type=res_type)
                reg_env[res_reg.full_name] = res_reg
        else:
            parts = rhs.split(None, 1)
            op_str = parts[0]
            rest = parts[1] if len(parts) > 1 else ""

        opcode = IROpcode(op_str)
        ins_id = fn.new_instr_id()
        default_t = res_type or self.types.i32_t

        if opcode == IROpcode.PHI:
            incoming: List[Tuple[str, IRValue]] = []
            for blk_lbl, val_s in re.findall(r"\[([^:\]]+):\s*([^\]]+)\]", rest):
                incoming.append((blk_lbl.strip(), self._parse_value(val_s.strip(), default_t, reg_env)))
            return IRInstruction(instr_id=ins_id, opcode=opcode, result=res_reg, phi_incoming=incoming)

        if opcode == IROpcode.BR:
            tgt = rest.replace("label", "").strip().lstrip("%")
            return IRInstruction(instr_id=ins_id, opcode=opcode, targets=[tgt])

        if opcode == IROpcode.COND_BR:
            parts = [p.strip() for p in rest.split(",")]
            cond = self._parse_value(parts[0], self.types.bool_t, reg_env)
            t1 = parts[1].replace("label", "").strip().lstrip("%")
            t2 = parts[2].replace("label", "").strip().lstrip("%")
            return IRInstruction(instr_id=ins_id, opcode=opcode, operands=[cond], targets=[t1, t2])

        if opcode == IROpcode.CALL:
            cm = re.match(r"@([A-Za-z_.$0-9]+)\((.*)\)$", rest.strip())
            if not cm:
                raise IRParseError(f"Malformed call instruction: {line}")
            callee = cm.group(1)
            args_str = cm.group(2).strip()
            args = [self._parse_value(a.strip(), self.types.i32_t, reg_env) for a in args_str.split(",") if a.strip()]
            return IRInstruction(instr_id=ins_id, opcode=opcode, result=res_reg, operands=args, callee_name=callee)

        # Strip optional memory order / rmw / target type suffixes
        mo = MemoryOrder.SEQ_CST
        mm = re.search(r"\[(relaxed|consume|acquire|release|acq_rel|seq_cst)\]", rest)
        if mm:
            mo = MemoryOrder(mm.group(1))
            rest = rest[:mm.start()].strip() + " " + rest[mm.end():].strip()

        target_t: Optional[Type] = None
        if " : " in rest:
            rest, tpart = rest.rsplit(" : ", 1)
            target_t = self._parse_type(tpart)

        operands = [
            self._parse_value(p.strip(), default_t, reg_env)
            for p in rest.split(",")
            if p.strip()
        ]
        return IRInstruction(
            instr_id=ins_id,
            opcode=opcode,
            result=res_reg,
            operands=operands,
            target_type=target_t,
            memory_order=mo,
        )

    def _parse_value(self, token: str, hint_t: Type, reg_env: Dict[str, IRRegister]) -> IRValue:
        t = token.strip()
        if t == "null":
            return IRConst(PointerType(self.types.void_t), 0, is_null=True)
        if t == "true":
            return IRConst(self.types.bool_t, True)
        if t == "false":
            return IRConst(self.types.bool_t, False)
        if t == "undef":
            return IRUndef(hint_t)
        if t.startswith("%"):
            return reg_env.get(t) or IRRegister(name=t[1:], ir_type=hint_t)
        if t.startswith("@"):
            return IRGlobalRef(name=t[1:], ir_type=PointerType(hint_t))
        try:
            return IRConst(hint_t, int(t, 0))
        except ValueError:
            try:
                return IRConst(self.types.f64_t, float(t))
            except ValueError:
                return IRConst(hint_t, 0)
