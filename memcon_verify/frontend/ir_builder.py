"""AST-to-SSA-IR Builder with Cytron Iterated Dominance Frontier Mem2Reg promotion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..core.source import SourceSpan
from ..core.types import (
    ArrayType,
    AtomicType,
    EnumType,
    FloatType,
    FunctionType,
    IntType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    TypeRegistry,
    UnionType,
    VoidType,
)
from .ast import (
    ASTNode,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CaseStmt,
    CastExpr,
    ContinueStmt,
    DoWhileStmt,
    EmptyStmt,
    EnumDecl,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDecl,
    GotoStmt,
    IdentExpr,
    IfStmt,
    IndexExpr,
    InitListExpr,
    LabelStmt,
    LiteralExpr,
    MemberExpr,
    ReturnStmt,
    SizeofExpr,
    Stmt,
    SwitchStmt,
    TernaryExpr,
    TranslationUnit,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)
from .ir import (
    AtomicRMWOp,
    BasicBlock,
    IRConst,
    IRFunction,
    IRFunctionRef,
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


@dataclass
class _SwitchCtx:
    end_label: str
    cases: List[Tuple[Optional[int], str]] = field(default_factory=list)


class IRBuilder:
    """Lowers a type-checked TranslationUnit into SSA IRModule."""

    def __init__(self, module_name: str, type_registry: TypeRegistry) -> None:
        self.module = IRModule(name=module_name, type_registry=type_registry)
        self.types = type_registry
        self._enum_consts: Dict[str, int] = {}
        self._global_vars: Dict[str, IRGlobalVar] = {}
        self._string_counter = 0

        # Per-function state
        self._fn: Optional[IRFunction] = None
        self._cur_blk: Optional[BasicBlock] = None
        self._scopes: List[Dict[str, Tuple[IRRegister, Type]]] = []
        self._break_targets: List[str] = []
        self._continue_targets: List[str] = []
        self._switch_stack: List[_SwitchCtx] = []
        self._labels: Dict[str, BasicBlock] = {}
        self._address_taken_slots: Set[IRRegister] = set()
        self._promotable_slots: Dict[IRRegister, Type] = {}

    def build(self, tu: TranslationUnit) -> IRModule:
        # 1. Register enums, globals, and function headers first
        for decl in tu.decls:
            if isinstance(decl, EnumDecl):
                for ev in decl.enumerators:
                    self._enum_consts[ev.name] = ev.resolved_value
            elif isinstance(decl, VarDecl):
                init_val = self._eval_static_init(decl.initializer) if decl.initializer else None
                gvar = IRGlobalVar(
                    name=decl.name,
                    value_type=decl.var_type,
                    initializer=init_val,
                    is_const=decl.is_const,
                    is_static=decl.is_static,
                    span=decl.span,
                )
                self._global_vars[decl.name] = gvar
                self.module.add_global(gvar)
            elif isinstance(decl, FunctionDecl):
                fn = self._create_ir_function_stub(decl)
                self.module.add_function(fn)

        # 2. Lower function bodies
        for decl in tu.decls:
            if isinstance(decl, FunctionDecl) and decl.body is not None:
                self._lower_function(decl)

        self.module.rebuild_call_graph()
        return self.module

    def _create_ir_function_stub(self, decl: FunctionDecl) -> IRFunction:
        existing = self.module.get_function(decl.name)
        if existing is not None and not existing.is_declaration:
            return existing
        fn = existing or IRFunction(
            name=decl.name,
            return_type=decl.return_type,
            is_declaration=(decl.body is None),
            is_variadic=decl.is_variadic,
            span=decl.span,
        )
        fn.return_type = decl.return_type
        fn.is_declaration = decl.body is None
        fn.is_variadic = decl.is_variadic
        fn.span = decl.span
        if not fn.parameters:
            for p in decl.params:
                reg = fn.new_register(p.param_type, hint=f"arg_{p.name}", source_name=p.name)
                fn.parameters.append(IRParameter(name=p.name, ir_type=p.param_type, register=reg))
        return fn

    def _eval_static_init(self, expr: Optional[Expr]) -> Optional[object]:
        if expr is None:
            return None
        if isinstance(expr, LiteralExpr):
            if expr.kind in ("int", "char", "bool", "float"):
                return IRConst(expr.resolved_type or self.types.i32_t, expr.value)
            if expr.kind == "string":
                return IRConst(self.types.char_ptr_t, expr.value)
        if isinstance(expr, CastExpr):
            inner = self._eval_static_init(expr.expr)
            if isinstance(inner, IRConst) and inner.value == 0 and isinstance(expr.target_type, PointerType):
                return IRConst(expr.target_type, 0, is_null=True)
            return inner
        if isinstance(expr, UnaryExpr) and expr.op == "-":
            inner = self._eval_static_init(expr.operand)
            if isinstance(inner, IRConst) and isinstance(inner.value, (int, float)):
                return IRConst(inner.ir_type, -inner.value)
        if isinstance(expr, InitListExpr):
            return [self._eval_static_init(el) for el in expr.elements]
        return None

    def _emit(
        self,
        opcode: IROpcode,
        operands: Optional[List[IRValue]] = None,
        result_type: Optional[Type] = None,
        hint: str = "t",
        source_name: str = "",
        span: Optional[SourceSpan] = None,
        **kwargs: object,
    ) -> IRInstruction:
        assert self._fn is not None and self._cur_blk is not None
        res_reg: Optional[IRRegister] = None
        if result_type is not None and not isinstance(result_type, VoidType):
            res_reg = self._fn.new_register(result_type, hint=hint, source_name=source_name)
        instr = IRInstruction(
            instr_id=self._fn.new_instr_id(),
            opcode=opcode,
            result=res_reg,
            operands=list(operands or []),
            span=span,
            **kwargs,  # type: ignore[arg-type]
        )
        self._cur_blk.append(instr)
        return instr

    def _emit_br(self, target_lbl: str, span: Optional[SourceSpan] = None) -> None:
        assert self._cur_blk is not None
        if not self._cur_blk.is_terminated:
            self._emit(IROpcode.BR, targets=[target_lbl], span=span)

    def _emit_cond_br(
        self, cond: IRValue, true_lbl: str, false_lbl: str, span: Optional[SourceSpan] = None
    ) -> None:
        assert self._cur_blk is not None
        if not self._cur_blk.is_terminated:
            cond_bool = self._to_bool(cond, span)
            self._emit(IROpcode.COND_BR, operands=[cond_bool], targets=[true_lbl, false_lbl], span=span)

    def _to_bool(self, val: IRValue, span: Optional[SourceSpan] = None) -> IRValue:
        if val.ir_type.kind == TypeKind.BOOL:
            return val
        if isinstance(val, IRConst):
            if val.is_null:
                return IRConst(self.types.bool_t, False)
            return IRConst(self.types.bool_t, bool(val.value))
        zero = (
            IRConst(val.ir_type, 0, is_null=True)
            if isinstance(val.ir_type, PointerType)
            else IRConst(val.ir_type, 0)
        )
        ins = self._emit(IROpcode.CMP_NE, [val, zero], result_type=self.types.bool_t, hint="cond", span=span)
        assert ins.result is not None
        return ins.result

    def _lookup_local(self, name: str) -> Optional[Tuple[IRRegister, Type]]:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _lower_function(self, decl: FunctionDecl) -> None:
        fn = self._create_ir_function_stub(decl)
        self._fn = fn
        self._scopes = [{}]
        self._break_targets = []
        self._continue_targets = []
        self._switch_stack = []
        self._labels = {}
        self._address_taken_slots = set()
        self._promotable_slots = {}

        entry = fn.create_block("entry")
        fn.entry_block = entry.label
        self._cur_blk = entry

        # Spill parameters to stack slots so Mem2Reg promotes non-address-taken ones cleanly
        for param in fn.parameters:
            slot_type = PointerType(param.ir_type)
            alloca = self._emit(
                IROpcode.ALLOCA,
                result_type=slot_type,
                hint=f"{param.name}_addr",
                source_name=param.name,
                target_type=param.ir_type,
                alloc_size_bytes=param.ir_type.size_bytes(self.types.layout),
                span=decl.span,
            )
            assert alloca.result is not None
            self._emit(IROpcode.STORE, [param.register, alloca.result], span=decl.span)
            self._scopes[-1][param.name] = (alloca.result, param.ir_type)
            if self._is_promotable_type(param.ir_type):
                self._promotable_slots[alloca.result] = param.ir_type

        assert decl.body is not None
        self._lower_block(decl.body, create_scope=False)

        # Ensure every block has a terminator
        for lbl in fn.block_order:
            blk = fn.blocks[lbl]
            if not blk.is_terminated:
                self._cur_blk = blk
                if fn.return_type.kind == TypeKind.VOID:
                    self._emit(IROpcode.RET, [], span=decl.span)
                else:
                    self._emit(IROpcode.RET, [IRConst(fn.return_type, 0)], span=decl.span)

        fn.rebuild_cfg_edges()
        self._promote_mem2reg(fn)
        self._fn = None
        self._cur_blk = None

    @staticmethod
    def _is_promotable_type(t: Type) -> bool:
        return t.is_scalar() and not t.is_sync_object() and t.kind != TypeKind.ATOMIC

    def _lower_block(self, block: BlockStmt, create_scope: bool = True) -> None:
        if create_scope:
            self._scopes.append({})
        for item in block.items:
            if isinstance(item, VarDecl):
                self._lower_var_decl(item)
            elif isinstance(item, Stmt):
                self._lower_stmt(item)
        if create_scope:
            self._scopes.pop()

    def _lower_var_decl(self, decl: VarDecl) -> None:
        assert self._fn is not None and self._cur_blk is not None
        if decl.is_static:
            # Function-local static lives as module global
            gname = f"{self._fn.name}.{decl.name}"
            init_val = self._eval_static_init(decl.initializer) if decl.initializer else None
            gvar = IRGlobalVar(name=gname, value_type=decl.var_type, initializer=init_val, is_static=True, span=decl.span)
            self.module.add_global(gvar)
            self._global_vars[decl.name] = gvar
            return

        slot_type = PointerType(decl.var_type)
        # Emit alloca in entry block for clean dominance across loops/gotos
        entry_blk = self._fn.blocks[self._fn.entry_block]
        slot_reg = self._fn.new_register(slot_type, hint=f"{decl.name}_addr", source_name=decl.name)
        alloca_ins = IRInstruction(
            instr_id=self._fn.new_instr_id(),
            opcode=IROpcode.ALLOCA,
            result=slot_reg,
            target_type=decl.var_type,
            alloc_size_bytes=decl.var_type.size_bytes(self.types.layout),
            span=decl.span,
        )
        entry_blk.insert_before_terminator(alloca_ins)
        self._scopes[-1][decl.name] = (slot_reg, decl.var_type)
        if self._is_promotable_type(decl.var_type):
            self._promotable_slots[slot_reg] = decl.var_type

        if decl.initializer is not None:
            if isinstance(decl.initializer, InitListExpr):
                self._lower_init_list(slot_reg, decl.var_type, decl.initializer)
            else:
                val = self._lower_expr(decl.initializer)
                val = self._coerce(val, decl.var_type, decl.span)
                self._emit(IROpcode.STORE, [val, slot_reg], span=decl.span)

    def _lower_init_list(self, base_ptr: IRRegister, target_t: Type, init: InitListExpr) -> None:
        if isinstance(target_t, ArrayType):
            for idx, el in enumerate(init.elements):
                gep = self._emit(
                    IROpcode.GEP,
                    [base_ptr, IRConst(self.types.i64_t, idx)],
                    result_type=PointerType(target_t.element),
                    hint="elem",
                    span=init.span,
                )
                assert gep.result is not None
                if isinstance(el, InitListExpr):
                    self._lower_init_list(gep.result, target_t.element, el)
                else:
                    val = self._coerce(self._lower_expr(el), target_t.element, el.span)
                    self._emit(IROpcode.STORE, [val, gep.result], span=el.span)
        elif isinstance(target_t, StructType):
            for idx, el in enumerate(init.elements):
                fname = init.field_names[idx] if idx < len(init.field_names) else None
                f_idx = target_t.field_index(fname) if fname else idx
                if f_idx is None or f_idx >= len(target_t.fields):
                    continue
                fld = target_t.fields[f_idx]
                gep = self._emit(
                    IROpcode.GEP,
                    [base_ptr, IRConst(self.types.i32_t, f_idx)],
                    result_type=PointerType(fld.field_type),
                    hint=f"fld_{fld.name}",
                    field_name=fld.name,
                    field_index=f_idx,
                    span=el.span,
                )
                assert gep.result is not None
                if isinstance(el, InitListExpr):
                    self._lower_init_list(gep.result, fld.field_type, el)
                else:
                    val = self._coerce(self._lower_expr(el), fld.field_type, el.span)
                    self._emit(IROpcode.STORE, [val, gep.result], span=el.span)

    def _lower_stmt(self, stmt: Stmt) -> None:
        assert self._fn is not None and self._cur_blk is not None
        if isinstance(stmt, EmptyStmt):
            return
        if isinstance(stmt, BlockStmt):
            self._lower_block(stmt, create_scope=True)
            return
        if isinstance(stmt, ExprStmt):
            self._lower_expr(stmt.expr)
            return
        if isinstance(stmt, IfStmt):
            cond = self._lower_expr(stmt.cond)
            then_blk = self._fn.create_block("if_then")
            merge_blk = self._fn.create_block("if_end")
            else_blk = self._fn.create_block("if_else") if stmt.else_branch else merge_blk
            self._emit_cond_br(cond, then_blk.label, else_blk.label, stmt.span)

            self._cur_blk = then_blk
            self._lower_stmt(stmt.then_branch)
            self._emit_br(merge_blk.label, stmt.span)

            if stmt.else_branch is not None:
                self._cur_blk = else_blk
                self._lower_stmt(stmt.else_branch)
                self._emit_br(merge_blk.label, stmt.span)

            self._cur_blk = merge_blk
            return

        if isinstance(stmt, WhileStmt):
            cond_blk = self._fn.create_block("while_cond")
            body_blk = self._fn.create_block("while_body")
            end_blk = self._fn.create_block("while_end")
            self._emit_br(cond_blk.label, stmt.span)

            self._cur_blk = cond_blk
            cond = self._lower_expr(stmt.cond)
            self._emit_cond_br(cond, body_blk.label, end_blk.label, stmt.span)

            self._break_targets.append(end_blk.label)
            self._continue_targets.append(cond_blk.label)
            self._cur_blk = body_blk
            self._lower_stmt(stmt.body)
            self._emit_br(cond_blk.label, stmt.span)
            self._continue_targets.pop()
            self._break_targets.pop()

            self._cur_blk = end_blk
            return

        if isinstance(stmt, DoWhileStmt):
            body_blk = self._fn.create_block("do_body")
            cond_blk = self._fn.create_block("do_cond")
            end_blk = self._fn.create_block("do_end")
            self._emit_br(body_blk.label, stmt.span)

            self._break_targets.append(end_blk.label)
            self._continue_targets.append(cond_blk.label)
            self._cur_blk = body_blk
            self._lower_stmt(stmt.body)
            self._emit_br(cond_blk.label, stmt.span)

            self._cur_blk = cond_blk
            cond = self._lower_expr(stmt.cond)
            self._emit_cond_br(cond, body_blk.label, end_blk.label, stmt.span)
            self._continue_targets.pop()
            self._break_targets.pop()

            self._cur_blk = end_blk
            return

        if isinstance(stmt, ForStmt):
            self._scopes.append({})
            if isinstance(stmt.init, VarDecl):
                self._lower_var_decl(stmt.init)
            elif isinstance(stmt.init, BlockStmt):
                self._lower_block(stmt.init, create_scope=False)
            elif isinstance(stmt.init, Expr):
                self._lower_expr(stmt.init)

            cond_blk = self._fn.create_block("for_cond")
            body_blk = self._fn.create_block("for_body")
            step_blk = self._fn.create_block("for_step")
            end_blk = self._fn.create_block("for_end")
            self._emit_br(cond_blk.label, stmt.span)

            self._cur_blk = cond_blk
            if stmt.cond is not None:
                cond = self._lower_expr(stmt.cond)
                self._emit_cond_br(cond, body_blk.label, end_blk.label, stmt.span)
            else:
                self._emit_br(body_blk.label, stmt.span)

            self._break_targets.append(end_blk.label)
            self._continue_targets.append(step_blk.label)
            self._cur_blk = body_blk
            self._lower_stmt(stmt.body)
            self._emit_br(step_blk.label, stmt.span)

            self._cur_blk = step_blk
            if stmt.step is not None:
                self._lower_expr(stmt.step)
            self._emit_br(cond_blk.label, stmt.span)
            self._continue_targets.pop()
            self._break_targets.pop()

            self._scopes.pop()
            self._cur_blk = end_blk
            return

        if isinstance(stmt, SwitchStmt):
            cond = self._lower_expr(stmt.cond)
            switch_blk = self._cur_blk
            end_blk = self._fn.create_block("switch_end")
            ctx = _SwitchCtx(end_label=end_blk.label)
            self._switch_stack.append(ctx)
            self._break_targets.append(end_blk.label)

            fallthrough_blk = self._fn.create_block("switch_body")
            self._cur_blk = fallthrough_blk
            self._lower_block(stmt.body, create_scope=True)
            self._emit_br(end_blk.label, stmt.span)

            self._break_targets.pop()
            self._switch_stack.pop()

            # Patch switch terminator in switch_blk
            default_lbl = end_blk.label
            cases: List[Tuple[int, str]] = []
            for val, lbl in ctx.cases:
                if val is None:
                    default_lbl = lbl
                else:
                    cases.append((val, lbl))
            sw_ins = IRInstruction(
                instr_id=self._fn.new_instr_id(),
                opcode=IROpcode.SWITCH,
                operands=[cond],
                targets=[default_lbl],
                switch_cases=cases,
                span=stmt.span,
            )
            switch_blk.append(sw_ins)
            self._cur_blk = end_blk
            return

        if isinstance(stmt, CaseStmt):
            blk = self._fn.create_block("case" if stmt.value is not None else "default")
            self._emit_br(blk.label, stmt.span)
            self._cur_blk = blk
            if self._switch_stack:
                val_int = self._eval_static_int(stmt.value) if stmt.value is not None else None
                self._switch_stack[-1].cases.append((val_int, blk.label))
            self._lower_stmt(stmt.stmt)
            return

        if isinstance(stmt, BreakStmt):
            if self._break_targets:
                self._emit_br(self._break_targets[-1], stmt.span)
                self._cur_blk = self._fn.create_block("after_break")
            return

        if isinstance(stmt, ContinueStmt):
            if self._continue_targets:
                self._emit_br(self._continue_targets[-1], stmt.span)
                self._cur_blk = self._fn.create_block("after_continue")
            return

        if isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                val = self._lower_expr(stmt.value)
                val = self._coerce(val, self._fn.return_type, stmt.span)
                self._emit(IROpcode.RET, [val], span=stmt.span)
            else:
                self._emit(IROpcode.RET, [], span=stmt.span)
            self._cur_blk = self._fn.create_block("after_ret")
            return

        if isinstance(stmt, LabelStmt):
            lbl_blk = self._labels.get(stmt.label)
            if lbl_blk is None:
                lbl_blk = self._fn.create_block(f"lbl_{stmt.label}")
                self._labels[stmt.label] = lbl_blk
            self._emit_br(lbl_blk.label, stmt.span)
            self._cur_blk = lbl_blk
            self._lower_stmt(stmt.stmt)
            return

        if isinstance(stmt, GotoStmt):
            lbl_blk = self._labels.get(stmt.label)
            if lbl_blk is None:
                lbl_blk = self._fn.create_block(f"lbl_{stmt.label}")
                self._labels[stmt.label] = lbl_blk
            self._emit_br(lbl_blk.label, stmt.span)
            self._cur_blk = self._fn.create_block("after_goto")
            return

    def _eval_static_int(self, expr: Optional[Expr]) -> Optional[int]:
        if isinstance(expr, LiteralExpr) and expr.kind in ("int", "char", "bool"):
            return int(expr.value)
        if isinstance(expr, IdentExpr) and expr.name in self._enum_consts:
            return self._enum_consts[expr.name]
        if isinstance(expr, UnaryExpr) and expr.op == "-":
            v = self._eval_static_int(expr.operand)
            return -v if v is not None else None
        return None

    def _lower_lvalue(self, expr: Expr) -> IRValue:
        """Compute the address IRValue of an assignable expression."""
        if isinstance(expr, IdentExpr):
            local = self._lookup_local(expr.name)
            if local is not None:
                return local[0]
            gvar = self._global_vars.get(expr.name)
            if gvar is not None:
                return IRGlobalRef(name=gvar.name, ir_type=PointerType(gvar.value_type))
            fn = self.module.get_function(expr.name)
            if fn is not None:
                return IRFunctionRef(
                    name=fn.name,
                    ir_type=FunctionType(fn.return_type, tuple(p.ir_type for p in fn.parameters), fn.is_variadic),
                )
            return IRUndef(PointerType(expr.resolved_type or self.types.i32_t))

        if isinstance(expr, UnaryExpr) and expr.op == "*":
            return self._lower_expr(expr.operand)

        if isinstance(expr, IndexExpr):
            base_addr = self._lower_lvalue(expr.base) if isinstance(expr.base.resolved_type, ArrayType) else self._lower_expr(expr.base)
            idx_val = self._lower_expr(expr.index)
            elem_t = expr.resolved_type or self.types.i32_t
            ins = self._emit(
                IROpcode.GEP,
                [base_addr, idx_val],
                result_type=PointerType(elem_t),
                hint="idx_ptr",
                span=expr.span,
            )
            assert ins.result is not None
            return ins.result

        if isinstance(expr, MemberExpr):
            if expr.is_arrow:
                base_ptr = self._lower_expr(expr.base)
            else:
                base_ptr = self._lower_lvalue(expr.base)
            agg_t = expr.base.resolved_type
            if expr.is_arrow and isinstance(agg_t, PointerType):
                agg_t = agg_t.pointee
            f_idx = 0
            fld_t = expr.resolved_type or self.types.i32_t
            if isinstance(agg_t, StructType):
                fi = agg_t.field_index(expr.member)
                if fi is not None:
                    f_idx = fi
                    fld_t = agg_t.fields[fi].field_type
            elif isinstance(agg_t, UnionType):
                f_idx = 0
            ins = self._emit(
                IROpcode.GEP,
                [base_ptr, IRConst(self.types.i32_t, f_idx)],
                result_type=PointerType(fld_t),
                hint=f"fld_{expr.member}",
                field_name=expr.member,
                field_index=f_idx,
                span=expr.span,
            )
            assert ins.result is not None
            return ins.result

        return self._lower_expr(expr)

    def _lower_expr(self, expr: Expr) -> IRValue:
        assert self._fn is not None and self._cur_blk is not None
        t = expr.resolved_type or self.types.i32_t

        if isinstance(expr, LiteralExpr):
            if expr.kind == "string":
                self._string_counter += 1
                sname = f".str.{self._string_counter}"
                arr_t = ArrayType(self.types.char_t, len(str(expr.value)) + 1)
                gvar = IRGlobalVar(name=sname, value_type=arr_t, initializer=IRConst(self.types.char_ptr_t, expr.value), is_const=True)
                self.module.add_global(gvar)
                return IRGlobalRef(name=sname, ir_type=self.types.char_ptr_t)
            return IRConst(t, expr.value, is_null=False)

        if isinstance(expr, IdentExpr):
            if expr.name in self._enum_consts:
                return IRConst(self.types.i32_t, self._enum_consts[expr.name])
            if expr.name.startswith("memory_order_"):
                order_map = {
                    "memory_order_relaxed": 0,
                    "memory_order_consume": 1,
                    "memory_order_acquire": 2,
                    "memory_order_release": 3,
                    "memory_order_acq_rel": 4,
                    "memory_order_seq_cst": 5,
                }
                return IRConst(self.types.i32_t, order_map.get(expr.name, 5))
            local = self._lookup_local(expr.name)
            if local is not None:
                slot_reg, var_t = local
                # Array decays to pointer to element 0
                if isinstance(var_t, ArrayType):
                    gep = self._emit(
                        IROpcode.GEP,
                        [slot_reg, IRConst(self.types.i64_t, 0)],
                        result_type=PointerType(var_t.element),
                        hint=f"{expr.name}_decay",
                        span=expr.span,
                    )
                    assert gep.result is not None
                    return gep.result
                ld = self._emit(IROpcode.LOAD, [slot_reg], result_type=var_t, hint=expr.name, source_name=expr.name, span=expr.span)
                assert ld.result is not None
                return ld.result
            gvar = self._global_vars.get(expr.name)
            if gvar is not None:
                gref = IRGlobalRef(name=gvar.name, ir_type=PointerType(gvar.value_type))
                if isinstance(gvar.value_type, ArrayType):
                    return IRGlobalRef(name=gvar.name, ir_type=PointerType(gvar.value_type.element))
                ld = self._emit(IROpcode.LOAD, [gref], result_type=gvar.value_type, hint=expr.name, span=expr.span)
                assert ld.result is not None
                return ld.result
            fn = self.module.get_function(expr.name)
            if fn is not None:
                return IRFunctionRef(
                    name=fn.name,
                    ir_type=FunctionType(fn.return_type, tuple(p.ir_type for p in fn.parameters), fn.is_variadic),
                )
            return IRConst(t, 0)

        if isinstance(expr, CastExpr):
            if isinstance(expr.expr, InitListExpr):
                tmp_slot = self._emit(
                    IROpcode.ALLOCA,
                    result_type=PointerType(expr.target_type),
                    target_type=expr.target_type,
                    alloc_size_bytes=expr.target_type.size_bytes(self.types.layout),
                    span=expr.span,
                )
                assert tmp_slot.result is not None
                self._lower_init_list(tmp_slot.result, expr.target_type, expr.expr)
                ld = self._emit(IROpcode.LOAD, [tmp_slot.result], result_type=expr.target_type, span=expr.span)
                assert ld.result is not None
                return ld.result
            val = self._lower_expr(expr.expr)
            if isinstance(val, IRConst) and val.value == 0 and isinstance(expr.target_type, PointerType):
                return IRConst(expr.target_type, 0, is_null=True)
            return self._coerce(val, expr.target_type, expr.span)

        if isinstance(expr, SizeofExpr):
            sz_type = expr.target_type or (expr.target_expr.resolved_type if expr.target_expr else None)
            bytes_val = sz_type.size_bytes(self.types.layout) if sz_type else 8
            return IRConst(self.types.size_t, bytes_val)

        if isinstance(expr, UnaryExpr):
            if expr.op == "&":
                addr = self._lower_lvalue(expr.operand)
                if isinstance(addr, IRRegister):
                    self._address_taken_slots.add(addr)
                return addr
            if expr.op == "*":
                ptr = self._lower_expr(expr.operand)
                res_t = expr.resolved_type or (ptr.ir_type.pointee if isinstance(ptr.ir_type, PointerType) else self.types.i32_t)
                ld = self._emit(IROpcode.LOAD, [ptr], result_type=res_t, hint="deref", span=expr.span)
                assert ld.result is not None
                return ld.result
            if expr.op in ("pre++", "pre--", "post++", "post--"):
                addr = self._lower_lvalue(expr.operand)
                if isinstance(addr, IRRegister) and not (
                    isinstance(expr.operand, IdentExpr) and self._lookup_local(expr.operand.name) is not None
                ):
                    self._address_taken_slots.add(addr)
                val_t = expr.resolved_type or self.types.i32_t
                cur = self._emit(IROpcode.LOAD, [addr], result_type=val_t, hint="old", span=expr.span).result
                assert cur is not None
                delta = IRConst(self.types.i64_t if isinstance(val_t, PointerType) else val_t, 1)
                op = IROpcode.ADD if "++" in expr.op else IROpcode.SUB
                if isinstance(val_t, PointerType):
                    signed_delta = delta if op == IROpcode.ADD else IRConst(self.types.i64_t, -1)
                    nxt = self._emit(IROpcode.GEP, [cur, signed_delta], result_type=val_t, hint="nxt", span=expr.span).result
                else:
                    nxt = self._emit(op, [cur, delta], result_type=val_t, hint="nxt", span=expr.span).result
                assert nxt is not None
                self._emit(IROpcode.STORE, [nxt, addr], span=expr.span)
                return nxt if expr.op.startswith("pre") else cur

            val = self._lower_expr(expr.operand)
            if expr.op == "+":
                return val
            if expr.op == "-":
                ins = self._emit(IROpcode.NEG, [val], result_type=t, hint="neg", span=expr.span)
                assert ins.result is not None
                return ins.result
            if expr.op == "~":
                ins = self._emit(IROpcode.NOT, [val], result_type=t, hint="bnot", span=expr.span)
                assert ins.result is not None
                return ins.result
            if expr.op == "!":
                b = self._to_bool(val, expr.span)
                ins = self._emit(IROpcode.LNOT, [b], result_type=self.types.bool_t, hint="lnot", span=expr.span)
                assert ins.result is not None
                return self._coerce(ins.result, t, expr.span)

        if isinstance(expr, (IndexExpr, MemberExpr)):
            addr = self._lower_lvalue(expr)
            # Track address-taken base if it was a local struct/array slot? No, GEP accesses field, only mark non-GEP?
            # Actually GEP on local struct cannot be promoted anyway because struct isn't scalar!
            if isinstance(t, ArrayType):
                return addr
            ld = self._emit(IROpcode.LOAD, [addr], result_type=t, hint="ld", span=expr.span)
            assert ld.result is not None
            return ld.result

        if isinstance(expr, BinaryExpr):
            if expr.op == ",":
                self._lower_expr(expr.lhs)
                return self._lower_expr(expr.rhs)
            if expr.op in ("&&", "||"):
                return self._lower_short_circuit(expr)
            if expr.op == "=":
                rhs = self._lower_expr(expr.rhs)
                addr = self._lower_lvalue(expr.lhs)
                val_t = expr.lhs.resolved_type or t
                coerced = self._coerce(rhs, val_t, expr.span)
                self._emit(IROpcode.STORE, [coerced, addr], span=expr.span)
                return coerced
            if expr.op.endswith("=") and expr.op not in ("==", "!=", "<=", ">="):
                base_op = expr.op[:-1]
                addr = self._lower_lvalue(expr.lhs)
                val_t = expr.lhs.resolved_type or t
                lhs_val = self._emit(IROpcode.LOAD, [addr], result_type=val_t, hint="lhs", span=expr.span).result
                assert lhs_val is not None
                rhs_val = self._lower_expr(expr.rhs)
                res = self._lower_binop_values(base_op, lhs_val, rhs_val, val_t, expr.span)
                coerced = self._coerce(res, val_t, expr.span)
                self._emit(IROpcode.STORE, [coerced, addr], span=expr.span)
                return coerced

            lhs = self._lower_expr(expr.lhs)
            rhs = self._lower_expr(expr.rhs)
            return self._lower_binop_values(expr.op, lhs, rhs, t, expr.span)

        if isinstance(expr, TernaryExpr):
            cond = self._lower_expr(expr.cond)
            t_blk = self._fn.create_block("tern_true")
            f_blk = self._fn.create_block("tern_false")
            m_blk = self._fn.create_block("tern_merge")
            self._emit_cond_br(cond, t_blk.label, f_blk.label, expr.span)

            self._cur_blk = t_blk
            t_val = self._coerce(self._lower_expr(expr.then_expr), t, expr.span)
            t_end = self._cur_blk.label
            self._emit_br(m_blk.label, expr.span)

            self._cur_blk = f_blk
            f_val = self._coerce(self._lower_expr(expr.else_expr), t, expr.span)
            f_end = self._cur_blk.label
            self._emit_br(m_blk.label, expr.span)

            self._cur_blk = m_blk
            if t.kind == TypeKind.VOID:
                return IRConst(self.types.i32_t, 0)
            phi = self._emit(
                IROpcode.PHI,
                result_type=t,
                hint="tern",
                phi_incoming=[(t_end, t_val), (f_end, f_val)],
                span=expr.span,
            )
            assert phi.result is not None
            return phi.result

        if isinstance(expr, CallExpr):
            return self._lower_call(expr)

        return IRConst(t, 0)

    def _lower_short_circuit(self, expr: BinaryExpr) -> IRValue:
        assert self._fn is not None and self._cur_blk is not None
        is_and = expr.op == "&&"
        lhs_val = self._to_bool(self._lower_expr(expr.lhs), expr.lhs.span)
        lhs_blk = self._cur_blk.label
        rhs_blk = self._fn.create_block("sc_rhs")
        merge_blk = self._fn.create_block("sc_merge")

        if is_and:
            self._emit_cond_br(lhs_val, rhs_blk.label, merge_blk.label, expr.span)
        else:
            self._emit_cond_br(lhs_val, merge_blk.label, rhs_blk.label, expr.span)

        self._cur_blk = rhs_blk
        rhs_val = self._to_bool(self._lower_expr(expr.rhs), expr.rhs.span)
        rhs_end = self._cur_blk.label
        self._emit_br(merge_blk.label, expr.span)

        self._cur_blk = merge_blk
        short_const = IRConst(self.types.bool_t, False if is_and else True)
        phi = self._emit(
            IROpcode.PHI,
            result_type=self.types.bool_t,
            hint="sc",
            phi_incoming=[(lhs_blk, short_const), (rhs_end, rhs_val)],
            span=expr.span,
        )
        assert phi.result is not None
        return self._coerce(phi.result, expr.resolved_type or self.types.i32_t, expr.span)

    def _lower_binop_values(
        self, op: str, lhs: IRValue, rhs: IRValue, result_t: Type, span: SourceSpan
    ) -> IRValue:
        # Pointer arithmetic
        if isinstance(lhs.ir_type, PointerType) and op in ("+", "-"):
            if isinstance(rhs.ir_type, PointerType) and op == "-":
                ins = self._emit(IROpcode.PTR_DIFF, [lhs, rhs], result_type=result_t, hint="pdiff", span=span)
                assert ins.result is not None
                return ins.result
            idx = rhs if op == "+" else self._emit(IROpcode.NEG, [rhs], result_type=rhs.ir_type, hint="neg_idx", span=span).result
            assert idx is not None
            ins = self._emit(IROpcode.GEP, [lhs, idx], result_type=lhs.ir_type, hint="ptr_add", span=span)
            assert ins.result is not None
            return ins.result

        cmp_map = {
            "==": IROpcode.CMP_EQ,
            "!=": IROpcode.CMP_NE,
            "<": IROpcode.CMP_SLT,
            "<=": IROpcode.CMP_SLE,
            ">": IROpcode.CMP_SGT,
            ">=": IROpcode.CMP_SGE,
        }
        if op in cmp_map:
            is_unsigned = (isinstance(lhs.ir_type, IntType) and not lhs.ir_type.signed) or (
                isinstance(rhs.ir_type, IntType) and not rhs.ir_type.signed
            )
            opcode = cmp_map[op]
            if is_unsigned and op in ("<", "<=", ">", ">="):
                opcode = {
                    "<": IROpcode.CMP_ULT,
                    "<=": IROpcode.CMP_ULE,
                    ">": IROpcode.CMP_UGT,
                    ">=": IROpcode.CMP_UGE,
                }[op]
            common_t = self._common_cmp_type(lhs.ir_type, rhs.ir_type)
            cl = self._coerce(lhs, common_t, span)
            cr = self._coerce(rhs, common_t, span)
            ins = self._emit(opcode, [cl, cr], result_type=self.types.bool_t, hint="cmp", span=span)
            assert ins.result is not None
            return self._coerce(ins.result, result_t, span)

        arith_map = {
            "+": IROpcode.ADD,
            "-": IROpcode.SUB,
            "*": IROpcode.MUL,
            "/": IROpcode.SDIV,
            "%": IROpcode.SREM,
            "&": IROpcode.AND,
            "|": IROpcode.OR,
            "^": IROpcode.XOR,
            "<<": IROpcode.SHL,
            ">>": IROpcode.ASHR,
        }
        opcode = arith_map[op]
        is_unsigned = isinstance(result_t, IntType) and not result_t.signed
        if is_unsigned:
            if opcode == IROpcode.SDIV:
                opcode = IROpcode.UDIV
            elif opcode == IROpcode.SREM:
                opcode = IROpcode.UREM
            elif opcode == IROpcode.ASHR:
                opcode = IROpcode.LSHR
        cl = self._coerce(lhs, result_t, span)
        cr = self._coerce(rhs, result_t, span)
        ins = self._emit(opcode, [cl, cr], result_type=result_t, hint="tmp", span=span)
        assert ins.result is not None
        return ins.result

    def _common_cmp_type(self, lt: Type, rt: Type) -> Type:
        if isinstance(lt, PointerType):
            return lt
        if isinstance(rt, PointerType):
            return rt
        return self.types.usual_arithmetic_conversion(lt, rt)

    def _coerce(self, val: IRValue, target: Type, span: Optional[SourceSpan]) -> IRValue:
        if val.ir_type == target:
            return val
        if isinstance(val, IRConst):
            if isinstance(target, PointerType) and val.value == 0:
                return IRConst(target, 0, is_null=True)
            if target.kind == TypeKind.BOOL:
                return IRConst(target, bool(val.value) and not val.is_null)
            if isinstance(target, IntType) and isinstance(val.value, (int, bool)):
                return IRConst(target, int(val.value))
        ins = self._emit(
            IROpcode.CAST, [val], result_type=target, target_type=target, hint="cast", span=span
        )
        assert ins.result is not None
        return ins.result

    def _lower_call(self, expr: CallExpr) -> IRValue:
        res_t = expr.resolved_type or self.types.i32_t
        if isinstance(expr.callee, IdentExpr):
            name = expr.callee.name
            is_fn_ptr_var = self._lookup_local(name) is not None or (
                name in self._global_vars and self.module.get_function(name) is None
            )
            if not is_fn_ptr_var:
                args = [self._lower_expr(a) for a in expr.args]

                # Intrinsic / Memory / Concurrency mapping
                intrinsic = self._try_lower_builtin_call(name, args, res_t, expr.span)
                if intrinsic is not None:
                    return intrinsic

                fn = self.module.get_function(name)
                if fn is not None:
                    coerced_args = [
                        self._coerce(a, fn.parameters[i].ir_type, expr.span) if i < len(fn.parameters) else a
                        for i, a in enumerate(args)
                    ]
                else:
                    coerced_args = args
                ins = self._emit(
                    IROpcode.CALL,
                    coerced_args,
                    result_type=res_t,
                    callee_name=name,
                    hint="call",
                    span=expr.span,
                )
                return ins.result if ins.result is not None else IRConst(self.types.i32_t, 0)

        fn_ptr = self._lower_expr(expr.callee)
        args = [self._lower_expr(a) for a in expr.args]
        ins = self._emit(
            IROpcode.INDIRECT_CALL,
            [fn_ptr, *args],
            result_type=res_t,
            hint="icall",
            span=expr.span,
        )
        return ins.result if ins.result is not None else IRConst(self.types.i32_t, 0)

    def _try_lower_builtin_call(
        self, name: str, args: List[IRValue], res_t: Type, span: SourceSpan
    ) -> Optional[IRValue]:
        def emit_op(op: IROpcode, ops: List[IRValue], r_type: Type = res_t, **kw: object) -> IRValue:
            ins = self._emit(op, ops, result_type=r_type, hint=op.value, span=span, **kw)
            return ins.result if ins.result is not None else IRConst(self.types.i32_t, 0)

        # Memory management
        if name == "malloc":
            return emit_op(IROpcode.MALLOC, args[:1], r_type=self.types.void_ptr_t)
        if name == "calloc":
            return emit_op(IROpcode.CALLOC, args[:2], r_type=self.types.void_ptr_t)
        if name == "realloc":
            return emit_op(IROpcode.REALLOC, args[:2], r_type=self.types.void_ptr_t)
        if name == "aligned_alloc" and len(args) >= 2:
            return emit_op(IROpcode.MALLOC, [args[1]], r_type=self.types.void_ptr_t)
        if name == "free":
            emit_op(IROpcode.FREE, args[:1], r_type=self.types.void_t)
            return IRConst(self.types.i32_t, 0)
        if name == "memcpy":
            return emit_op(IROpcode.MEMCPY, args[:3], r_type=self.types.void_ptr_t)
        if name == "memmove":
            return emit_op(IROpcode.MEMMOVE, args[:3], r_type=self.types.void_ptr_t)
        if name == "memset":
            return emit_op(IROpcode.MEMSET, args[:3], r_type=self.types.void_ptr_t)

        # Threads
        if name == "pthread_create":
            callee = args[2].name if len(args) >= 3 and isinstance(args[2], IRFunctionRef) else None
            return emit_op(IROpcode.THREAD_SPAWN, args[:4], callee_name=callee)
        if name == "pthread_join":
            return emit_op(IROpcode.THREAD_JOIN, args[:2])
        if name == "pthread_detach":
            return emit_op(IROpcode.THREAD_DETACH, args[:1])
        if name == "pthread_exit":
            emit_op(IROpcode.THREAD_EXIT, args[:1], r_type=self.types.void_t)
            assert self._fn is not None
            self._cur_blk = self._fn.create_block("after_texit")
            return IRConst(self.types.i32_t, 0)

        # Mutexes & Spinlocks
        if name in ("pthread_mutex_init", "pthread_spin_init"):
            return emit_op(IROpcode.MUTEX_INIT, args[:2])
        if name in ("pthread_mutex_destroy", "pthread_spin_destroy"):
            return emit_op(IROpcode.MUTEX_DESTROY, args[:1])
        if name in ("pthread_mutex_lock", "pthread_spin_lock"):
            return emit_op(IROpcode.MUTEX_LOCK, args[:1])
        if name in ("pthread_mutex_trylock", "pthread_spin_trylock"):
            return emit_op(IROpcode.MUTEX_TRYLOCK, args[:1])
        if name in ("pthread_mutex_unlock", "pthread_spin_unlock"):
            return emit_op(IROpcode.MUTEX_UNLOCK, args[:1])

        # RWLocks
        if name == "pthread_rwlock_init":
            return emit_op(IROpcode.MUTEX_INIT, args[:2])
        if name == "pthread_rwlock_destroy":
            return emit_op(IROpcode.MUTEX_DESTROY, args[:1])
        if name == "pthread_rwlock_rdlock":
            return emit_op(IROpcode.RWLOCK_RDLOCK, args[:1])
        if name == "pthread_rwlock_wrlock":
            return emit_op(IROpcode.RWLOCK_WRLOCK, args[:1])
        if name == "pthread_rwlock_tryrdlock":
            return emit_op(IROpcode.RWLOCK_TRYRDLOCK, args[:1])
        if name == "pthread_rwlock_trywrlock":
            return emit_op(IROpcode.RWLOCK_TRYWRLOCK, args[:1])
        if name == "pthread_rwlock_unlock":
            return emit_op(IROpcode.RWLOCK_UNLOCK, args[:1])

        # Semaphores, Condvars, Barriers
        if name == "sem_init":
            return emit_op(IROpcode.SEM_INIT, args[:3])
        if name == "sem_wait":
            return emit_op(IROpcode.SEM_WAIT, args[:1])
        if name == "sem_post":
            return emit_op(IROpcode.SEM_POST, args[:1])
        if name == "sem_destroy":
            return emit_op(IROpcode.SEM_DESTROY, args[:1])
        if name == "pthread_cond_wait":
            return emit_op(IROpcode.COND_WAIT, args[:2])
        if name == "pthread_cond_signal":
            return emit_op(IROpcode.COND_SIGNAL, args[:1])
        if name == "pthread_cond_broadcast":
            return emit_op(IROpcode.COND_BROADCAST, args[:1])
        if name == "pthread_barrier_init":
            return emit_op(IROpcode.BARRIER_INIT, args[:3])
        if name == "pthread_barrier_wait":
            return emit_op(IROpcode.BARRIER_WAIT, args[:1])

        # Atomics
        if name in ("atomic_load", "atomic_load_explicit"):
            mo = self._parse_mem_order(args[1] if len(args) > 1 else None)
            return emit_op(IROpcode.ATOMIC_LOAD, args[:1], memory_order=mo)
        if name in ("atomic_store", "atomic_store_explicit"):
            mo = self._parse_mem_order(args[2] if len(args) > 2 else None)
            emit_op(IROpcode.ATOMIC_STORE, args[:2], r_type=self.types.void_t, memory_order=mo)
            return IRConst(self.types.i32_t, 0)
        if name == "atomic_fetch_add":
            return emit_op(IROpcode.ATOMIC_RMW, args[:2], rmw_op=AtomicRMWOp.ADD)
        if name == "atomic_fetch_sub":
            return emit_op(IROpcode.ATOMIC_RMW, args[:2], rmw_op=AtomicRMWOp.SUB)
        if name == "atomic_exchange":
            return emit_op(IROpcode.ATOMIC_RMW, args[:2], rmw_op=AtomicRMWOp.XCHG)
        if name == "atomic_compare_exchange_strong":
            return emit_op(IROpcode.ATOMIC_CAS, args[:3], r_type=self.types.bool_t)
        if name == "atomic_thread_fence":
            mo = self._parse_mem_order(args[0] if args else None)
            emit_op(IROpcode.FENCE, [], r_type=self.types.void_t, memory_order=mo)
            return IRConst(self.types.i32_t, 0)

        # Verification intrinsics
        if name == "__VERIFIER_assert":
            cond = self._to_bool(args[0], span) if args else IRConst(self.types.bool_t, False)
            emit_op(IROpcode.ASSERT, [cond], r_type=self.types.void_t)
            return IRConst(self.types.i32_t, 0)
        if name == "__VERIFIER_assume":
            cond = self._to_bool(args[0], span) if args else IRConst(self.types.bool_t, True)
            emit_op(IROpcode.ASSUME, [cond], r_type=self.types.void_t)
            return IRConst(self.types.i32_t, 0)
        if name in ("__VERIFIER_nondet_int", "__VERIFIER_nondet_uint", "__VERIFIER_nondet_bool", "__VERIFIER_nondet_long"):
            return emit_op(IROpcode.NONDET, [], r_type=res_t, callee_name=name)
        if name == "__VERIFIER_atomic_begin":
            emit_op(IROpcode.ATOMIC_BEGIN, [], r_type=self.types.void_t)
            return IRConst(self.types.i32_t, 0)
        if name == "__VERIFIER_atomic_end":
            emit_op(IROpcode.ATOMIC_END, [], r_type=self.types.void_t)
            return IRConst(self.types.i32_t, 0)

        return None

    @staticmethod
    def _parse_mem_order(val: Optional[IRValue]) -> MemoryOrder:
        if isinstance(val, IRConst) and isinstance(val.value, int):
            mapping = {
                0: MemoryOrder.RELAXED,
                1: MemoryOrder.CONSUME,
                2: MemoryOrder.ACQUIRE,
                3: MemoryOrder.RELEASE,
                4: MemoryOrder.ACQ_REL,
                5: MemoryOrder.SEQ_CST,
            }
            return mapping.get(val.value, MemoryOrder.SEQ_CST)
        return MemoryOrder.SEQ_CST

    def _promote_mem2reg(self, fn: IRFunction) -> None:
        """Promote non-address-taken scalar allocas into SSA registers & Phi nodes."""
        promotable = set(self._promotable_slots.keys()) - self._address_taken_slots
        if not promotable:
            return

        # Also disqualify any slot passed directly as call/gep/atomic/sync argument
        for _, ins in fn.all_instructions():
            if ins.opcode not in (IROpcode.LOAD, IROpcode.STORE, IROpcode.ALLOCA):
                for op in ins.operands:
                    if isinstance(op, IRRegister) and op in promotable:
                        promotable.discard(op)
            elif ins.opcode == IROpcode.STORE and len(ins.operands) >= 2:
                # If the stored VALUE (not destination) is the alloca itself, its address escapes
                if isinstance(ins.operands[0], IRRegister) and ins.operands[0] in promotable:
                    promotable.discard(ins.operands[0])
        if not promotable:
            return

        dom = fn.dominator_tree()
        reachable = set(dom.rpo)
        # Collect defining blocks for each promotable alloca
        def_blocks: Dict[IRRegister, Set[str]] = {slot: set() for slot in promotable}
        for lbl in fn.block_order:
            if lbl not in reachable:
                continue
            for ins in fn.blocks[lbl].instructions:
                if ins.opcode == IROpcode.STORE and len(ins.operands) >= 2:
                    dst = ins.operands[1]
                    if isinstance(dst, IRRegister) and dst in promotable:
                        def_blocks[dst].add(lbl)

        # Insert Phi nodes at Iterated Dominance Frontier
        phi_to_slot: Dict[int, IRRegister] = {}
        for slot in promotable:
            idf = dom.iterated_dominance_frontier(def_blocks[slot])
            slot_type = self._promotable_slots[slot]
            for blk_lbl in sorted(idf):
                if blk_lbl not in reachable:
                    continue
                blk = fn.blocks[blk_lbl]
                res = fn.new_register(slot_type, hint=slot.source_name or "phi", source_name=slot.source_name)
                phi = IRInstruction(
                    instr_id=fn.new_instr_id(),
                    opcode=IROpcode.PHI,
                    result=res,
                    phi_incoming=[(p, IRUndef(slot_type)) for p in blk.predecessors if p in reachable],
                    span=None,
                )
                blk.insert_phi(phi)
                phi_to_slot[phi.instr_id] = slot

        # Dominator-tree traversal renaming loads/stores/phis
        stacks: Dict[IRRegister, List[IRValue]] = {
            slot: [IRUndef(self._promotable_slots[slot])] for slot in promotable
        }
        load_replacements: Dict[IRRegister, IRValue] = {}
        removed_ids: Set[int] = set()

        def rename(blk_lbl: str) -> None:
            blk = fn.blocks[blk_lbl]
            pushed: List[IRRegister] = []

            for ins in blk.instructions:
                # Apply pending replacements in operands
                for old_r, new_v in list(load_replacements.items()):
                    ins.replace_operand(old_r, new_v)

                if ins.opcode == IROpcode.PHI and ins.instr_id in phi_to_slot:
                    slot = phi_to_slot[ins.instr_id]
                    assert ins.result is not None
                    stacks[slot].append(ins.result)
                    pushed.append(slot)
                elif ins.opcode == IROpcode.ALLOCA and ins.result in promotable:
                    removed_ids.add(ins.instr_id)
                elif ins.opcode == IROpcode.LOAD and ins.operands and isinstance(ins.operands[0], IRRegister):
                    slot = ins.operands[0]
                    if slot in promotable and ins.result is not None:
                        load_replacements[ins.result] = stacks[slot][-1]
                        removed_ids.add(ins.instr_id)
                elif ins.opcode == IROpcode.STORE and len(ins.operands) >= 2 and isinstance(ins.operands[1], IRRegister):
                    slot = ins.operands[1]
                    if slot in promotable:
                        val = ins.operands[0]
                        if isinstance(val, IRRegister) and val in load_replacements:
                            val = load_replacements[val]
                        stacks[slot].append(val)
                        pushed.append(slot)
                        removed_ids.add(ins.instr_id)

            # Populate outgoing edge phi incoming operands in CFG successors
            for succ_lbl in blk.successors:
                if succ_lbl not in reachable:
                    continue
                succ_blk = fn.blocks[succ_lbl]
                for phi in succ_blk.phis:
                    if phi.instr_id in phi_to_slot:
                        slot = phi_to_slot[phi.instr_id]
                        cur_val = stacks[slot][-1]
                        phi.phi_incoming = [
                            (b, cur_val if b == blk_lbl else v) for b, v in phi.phi_incoming
                        ]

            for child in dom.children.get(blk_lbl, ()):
                rename(child)

            for slot in reversed(pushed):
                stacks[slot].pop()

        if fn.entry_block in reachable:
            rename(fn.entry_block)

        # Apply remaining operand replacements and drop promoted instructions
        for lbl in fn.block_order:
            blk = fn.blocks[lbl]
            kept: List[IRInstruction] = []
            for ins in blk.instructions:
                if ins.instr_id in removed_ids:
                    continue
                for old_r, new_v in load_replacements.items():
                    ins.replace_operand(old_r, new_v)
                kept.append(ins)
            blk.instructions = kept
