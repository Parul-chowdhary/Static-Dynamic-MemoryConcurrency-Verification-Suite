"""Semantic Analyzer & Type Checker for SysC ASTs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from ..core.diagnostics import BugCategory, BugSeverity, Confidence, Diagnostic, EngineSource
from ..core.source import SourceSpan
from ..core.types import (
    ArrayType,
    AtomicType,
    EnumType,
    FunctionType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    TypeRegistry,
    UnionType,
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
    StructDecl,
    SwitchStmt,
    TernaryExpr,
    TranslationUnit,
    TypedefDecl,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)


@dataclass
class Symbol:
    name: str
    sym_type: Type
    decl: Optional[ASTNode] = None
    is_global: bool = False
    is_enum_const: bool = False
    enum_value: Optional[int] = None


class Scope:
    def __init__(self, parent: Optional[Scope] = None) -> None:
        self.parent = parent
        self.symbols: Dict[str, Symbol] = {}

    def define(self, sym: Symbol) -> None:
        self.symbols[sym.name] = sym

    def lookup(self, name: str) -> Optional[Symbol]:
        cur: Optional[Scope] = self
        while cur is not None:
            sym = cur.symbols.get(name)
            if sym is not None:
                return sym
            cur = cur.parent
        return None

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)


class SemanticAnalyzer:
    """Resolves symbols, validates types, checks control flow, and annotates AST Exprs."""

    def __init__(self, type_registry: TypeRegistry) -> None:
        self.types = type_registry
        self.global_scope = Scope()
        self.diagnostics: List[Diagnostic] = []
        self._current_func: Optional[FunctionDecl] = None
        self._loop_depth = 0
        self._switch_depth = 0
        self._func_labels: Set[str] = set()
        self._func_gotos: List[GotoStmt] = []
        self._register_implicit_builtins()

    def _register_implicit_builtins(self) -> None:
        """Pre-populate core memory/concurrency/verifier symbols if user omitted headers."""
        builtins = {
            "malloc": FunctionType(self.types.void_ptr_t, (self.types.size_t,)),
            "calloc": FunctionType(self.types.void_ptr_t, (self.types.size_t, self.types.size_t)),
            "realloc": FunctionType(self.types.void_ptr_t, (self.types.void_ptr_t, self.types.size_t)),
            "aligned_alloc": FunctionType(self.types.void_ptr_t, (self.types.size_t, self.types.size_t)),
            "free": FunctionType(self.types.void_t, (self.types.void_ptr_t,)),
            "memcpy": FunctionType(self.types.void_ptr_t, (self.types.void_ptr_t, self.types.void_ptr_t, self.types.size_t)),
            "memmove": FunctionType(self.types.void_ptr_t, (self.types.void_ptr_t, self.types.void_ptr_t, self.types.size_t)),
            "memset": FunctionType(self.types.void_ptr_t, (self.types.void_ptr_t, self.types.i32_t, self.types.size_t)),
            "abort": FunctionType(self.types.void_t, ()),
            "exit": FunctionType(self.types.void_t, (self.types.i32_t,)),
            "pthread_create": FunctionType(
                self.types.i32_t,
                (
                    PointerType(self.types.thread_t),
                    self.types.void_ptr_t,
                    PointerType(FunctionType(self.types.void_ptr_t, (self.types.void_ptr_t,))),
                    self.types.void_ptr_t,
                ),
            ),
            "pthread_join": FunctionType(self.types.i32_t, (self.types.thread_t, PointerType(self.types.void_ptr_t))),
            "pthread_detach": FunctionType(self.types.i32_t, (self.types.thread_t,)),
            "pthread_exit": FunctionType(self.types.void_t, (self.types.void_ptr_t,)),
            "pthread_mutex_init": FunctionType(self.types.i32_t, (PointerType(self.types.mutex_t), self.types.void_ptr_t)),
            "pthread_mutex_destroy": FunctionType(self.types.i32_t, (PointerType(self.types.mutex_t),)),
            "pthread_mutex_lock": FunctionType(self.types.i32_t, (PointerType(self.types.mutex_t),)),
            "pthread_mutex_trylock": FunctionType(self.types.i32_t, (PointerType(self.types.mutex_t),)),
            "pthread_mutex_unlock": FunctionType(self.types.i32_t, (PointerType(self.types.mutex_t),)),
            "pthread_rwlock_init": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t), self.types.void_ptr_t)),
            "pthread_rwlock_destroy": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_rwlock_rdlock": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_rwlock_wrlock": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_rwlock_tryrdlock": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_rwlock_trywrlock": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_rwlock_unlock": FunctionType(self.types.i32_t, (PointerType(self.types.rwlock_t),)),
            "pthread_spin_init": FunctionType(self.types.i32_t, (PointerType(self.types.spinlock_t), self.types.i32_t)),
            "pthread_spin_destroy": FunctionType(self.types.i32_t, (PointerType(self.types.spinlock_t),)),
            "pthread_spin_lock": FunctionType(self.types.i32_t, (PointerType(self.types.spinlock_t),)),
            "pthread_spin_trylock": FunctionType(self.types.i32_t, (PointerType(self.types.spinlock_t),)),
            "pthread_spin_unlock": FunctionType(self.types.i32_t, (PointerType(self.types.spinlock_t),)),
            "pthread_cond_init": FunctionType(self.types.i32_t, (PointerType(self.types.cond_t), self.types.void_ptr_t)),
            "pthread_cond_destroy": FunctionType(self.types.i32_t, (PointerType(self.types.cond_t),)),
            "pthread_cond_wait": FunctionType(self.types.i32_t, (PointerType(self.types.cond_t), PointerType(self.types.mutex_t))),
            "pthread_cond_signal": FunctionType(self.types.i32_t, (PointerType(self.types.cond_t),)),
            "pthread_cond_broadcast": FunctionType(self.types.i32_t, (PointerType(self.types.cond_t),)),
            "pthread_barrier_init": FunctionType(self.types.i32_t, (PointerType(self.types.barrier_t), self.types.void_ptr_t, self.types.u32_t)),
            "pthread_barrier_wait": FunctionType(self.types.i32_t, (PointerType(self.types.barrier_t),)),
            "sem_init": FunctionType(self.types.i32_t, (PointerType(self.types.sem_t), self.types.i32_t, self.types.u32_t)),
            "sem_wait": FunctionType(self.types.i32_t, (PointerType(self.types.sem_t),)),
            "sem_trywait": FunctionType(self.types.i32_t, (PointerType(self.types.sem_t),)),
            "sem_post": FunctionType(self.types.i32_t, (PointerType(self.types.sem_t),)),
            "sem_destroy": FunctionType(self.types.i32_t, (PointerType(self.types.sem_t),)),
            "atomic_thread_fence": FunctionType(self.types.void_t, (self.types.i32_t,)),
            "atomic_load": FunctionType(self.types.i32_t, (self.types.void_ptr_t,)),
            "atomic_load_explicit": FunctionType(self.types.i32_t, (self.types.void_ptr_t, self.types.i32_t)),
            "atomic_store": FunctionType(self.types.void_t, (self.types.void_ptr_t, self.types.i32_t)),
            "atomic_store_explicit": FunctionType(self.types.void_t, (self.types.void_ptr_t, self.types.i32_t, self.types.i32_t)),
            "atomic_fetch_add": FunctionType(self.types.i32_t, (self.types.void_ptr_t, self.types.i32_t)),
            "atomic_fetch_sub": FunctionType(self.types.i32_t, (self.types.void_ptr_t, self.types.i32_t)),
            "atomic_exchange": FunctionType(self.types.i32_t, (self.types.void_ptr_t, self.types.i32_t)),
            "atomic_compare_exchange_strong": FunctionType(self.types.bool_t, (self.types.void_ptr_t, PointerType(self.types.i32_t), self.types.i32_t)),
            "__VERIFIER_assert": FunctionType(self.types.void_t, (self.types.i32_t,)),
            "__VERIFIER_assume": FunctionType(self.types.void_t, (self.types.i32_t,)),
            "__VERIFIER_nondet_int": FunctionType(self.types.i32_t, ()),
            "__VERIFIER_nondet_uint": FunctionType(self.types.u32_t, ()),
            "__VERIFIER_nondet_bool": FunctionType(self.types.bool_t, ()),
            "__VERIFIER_nondet_long": FunctionType(self.types.i64_t, ()),
            "__VERIFIER_atomic_begin": FunctionType(self.types.void_t, ()),
            "__VERIFIER_atomic_end": FunctionType(self.types.void_t, ()),
        }
        for name, ftype in builtins.items():
            self.global_scope.define(Symbol(name=name, sym_type=ftype, is_global=True))

    def _error(self, msg: str, span: SourceSpan, severity: BugSeverity = BugSeverity.HIGH) -> None:
        self.diagnostics.append(
            Diagnostic(
                category=BugCategory.TYPE_ERROR,
                severity=severity,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.FRONTEND,
                message=msg,
                function_name=self._current_func.name if self._current_func else "<global>",
                span=span,
            )
        )

    def analyze(self, tu: TranslationUnit) -> List[Diagnostic]:
        # First pass: register globals, enums, structs, and function signatures
        for decl in tu.decls:
            if isinstance(decl, EnumDecl):
                for ev in decl.enumerators:
                    self.global_scope.define(
                        Symbol(
                            name=ev.name,
                            sym_type=self.types.i32_t,
                            decl=ev,
                            is_global=True,
                            is_enum_const=True,
                            enum_value=ev.resolved_value,
                        )
                    )
            elif isinstance(decl, FunctionDecl):
                ftype = FunctionType(
                    return_type=decl.return_type,
                    param_types=tuple(p.param_type for p in decl.params),
                    is_variadic=decl.is_variadic,
                )
                self.global_scope.define(Symbol(name=decl.name, sym_type=ftype, decl=decl, is_global=True))
            elif isinstance(decl, VarDecl):
                self.global_scope.define(Symbol(name=decl.name, sym_type=decl.var_type, decl=decl, is_global=True))
                if decl.initializer is not None:
                    self._check_expr(decl.initializer, self.global_scope, expected=decl.var_type)

        # Second pass: analyze function bodies
        for decl in tu.decls:
            if isinstance(decl, FunctionDecl) and decl.body is not None:
                self._analyze_function(decl)

        return list(self.diagnostics)

    def _analyze_function(self, fn: FunctionDecl) -> None:
        self._current_func = fn
        self._loop_depth = 0
        self._switch_depth = 0
        self._func_labels = set()
        self._func_gotos = []
        fn_scope = Scope(self.global_scope)
        for p in fn.params:
            fn_scope.define(Symbol(name=p.name, sym_type=p.param_type, decl=p))
        assert fn.body is not None
        self._analyze_block(fn.body, fn_scope, create_scope=False)
        for g in self._func_gotos:
            if g.label not in self._func_labels:
                self._error(f"Undefined label {g.label!r} in goto statement", g.span)
        self._current_func = None

    def _analyze_block(self, block: BlockStmt, scope: Scope, create_scope: bool = True) -> None:
        inner = Scope(scope) if create_scope else scope
        for item in block.items:
            if isinstance(item, VarDecl):
                if inner.lookup_local(item.name) is not None:
                    self._error(f"Redeclaration of local variable {item.name!r}", item.span, BugSeverity.MEDIUM)
                inner.define(Symbol(name=item.name, sym_type=item.var_type, decl=item))
                if item.initializer is not None:
                    self._check_expr(item.initializer, inner, expected=item.var_type)
            elif isinstance(item, Stmt):
                self._analyze_stmt(item, inner)

    def _analyze_stmt(self, stmt: Stmt, scope: Scope) -> None:
        if isinstance(stmt, BlockStmt):
            self._analyze_block(stmt, scope, create_scope=True)
        elif isinstance(stmt, EmptyStmt):
            return
        elif isinstance(stmt, ExprStmt):
            self._check_expr(stmt.expr, scope)
        elif isinstance(stmt, IfStmt):
            self._check_expr(stmt.cond, scope)
            self._analyze_stmt(stmt.then_branch, scope)
            if stmt.else_branch is not None:
                self._analyze_stmt(stmt.else_branch, scope)
        elif isinstance(stmt, WhileStmt):
            self._check_expr(stmt.cond, scope)
            self._loop_depth += 1
            self._analyze_stmt(stmt.body, scope)
            self._loop_depth -= 1
        elif isinstance(stmt, DoWhileStmt):
            self._loop_depth += 1
            self._analyze_stmt(stmt.body, scope)
            self._loop_depth -= 1
            self._check_expr(stmt.cond, scope)
        elif isinstance(stmt, ForStmt):
            loop_scope = Scope(scope)
            if isinstance(stmt.init, VarDecl):
                loop_scope.define(Symbol(name=stmt.init.name, sym_type=stmt.init.var_type, decl=stmt.init))
                if stmt.init.initializer is not None:
                    self._check_expr(stmt.init.initializer, loop_scope, expected=stmt.init.var_type)
            elif isinstance(stmt.init, BlockStmt):
                self._analyze_block(stmt.init, loop_scope, create_scope=False)
            elif isinstance(stmt.init, Expr):
                self._check_expr(stmt.init, loop_scope)
            if stmt.cond is not None:
                self._check_expr(stmt.cond, loop_scope)
            if stmt.step is not None:
                self._check_expr(stmt.step, loop_scope)
            self._loop_depth += 1
            self._analyze_stmt(stmt.body, loop_scope)
            self._loop_depth -= 1
        elif isinstance(stmt, SwitchStmt):
            self._check_expr(stmt.cond, scope)
            self._switch_depth += 1
            self._analyze_block(stmt.body, scope, create_scope=True)
            self._switch_depth -= 1
        elif isinstance(stmt, CaseStmt):
            if self._switch_depth == 0:
                self._error("case/default statement outside switch", stmt.span)
            if stmt.value is not None:
                self._check_expr(stmt.value, scope)
            self._analyze_stmt(stmt.stmt, scope)
        elif isinstance(stmt, LabelStmt):
            if stmt.label in self._func_labels:
                self._error(f"Duplicate label {stmt.label!r}", stmt.span)
            self._func_labels.add(stmt.label)
            self._analyze_stmt(stmt.stmt, scope)
        elif isinstance(stmt, GotoStmt):
            self._func_gotos.append(stmt)
        elif isinstance(stmt, BreakStmt):
            if self._loop_depth == 0 and self._switch_depth == 0:
                self._error("'break' statement not within loop or switch", stmt.span)
        elif isinstance(stmt, ContinueStmt):
            if self._loop_depth == 0:
                self._error("'continue' statement not within loop", stmt.span)
        elif isinstance(stmt, ReturnStmt):
            assert self._current_func is not None
            if stmt.value is not None:
                ret_t = self._check_expr(stmt.value, scope, expected=self._current_func.return_type)
                if self._current_func.return_type.kind == TypeKind.VOID and ret_t.kind != TypeKind.VOID:
                    self._error("Void function should not return a value", stmt.span, BugSeverity.MEDIUM)

    def _check_expr(self, expr: Expr, scope: Scope, expected: Optional[Type] = None) -> Type:
        if isinstance(expr, LiteralExpr):
            if expr.kind == "int":
                t: Type = self.types.u64_t if (expr.is_unsigned and expr.bit_width == 64) else (
                    self.types.i64_t if expr.bit_width == 64 else (
                        self.types.u32_t if expr.is_unsigned else self.types.i32_t
                    )
                )
            elif expr.kind == "float":
                t = self.types.f64_t
            elif expr.kind == "char":
                t = self.types.char_t
            elif expr.kind == "bool":
                t = self.types.bool_t
            elif expr.kind == "string":
                t = self.types.char_ptr_t
            else:
                t = self.types.void_ptr_t
            expr.resolved_type = t
            return t

        if isinstance(expr, IdentExpr):
            sym = scope.lookup(expr.name)
            if sym is None:
                # Special handling for memory order identifiers if stdatomic.h was omitted
                if expr.name.startswith("memory_order_"):
                    expr.resolved_type = self.types.i32_t
                    return self.types.i32_t
                self._error(f"Undeclared identifier {expr.name!r}", expr.span)
                expr.resolved_type = self.types.i32_t
                return self.types.i32_t
            expr.resolved_type = sym.sym_type
            expr.is_lvalue = not sym.is_enum_const and not isinstance(sym.sym_type, FunctionType)
            return sym.sym_type

        if isinstance(expr, InitListExpr):
            for el in expr.elements:
                self._check_expr(el, scope)
            expr.resolved_type = expected or self.types.void_t
            return expr.resolved_type

        if isinstance(expr, CastExpr):
            self._check_expr(expr.expr, scope, expected=expr.target_type)
            expr.resolved_type = expr.target_type
            return expr.target_type

        if isinstance(expr, SizeofExpr):
            if expr.target_expr is not None:
                self._check_expr(expr.target_expr, scope)
            expr.resolved_type = self.types.size_t
            return self.types.size_t

        if isinstance(expr, UnaryExpr):
            sub_t = self._check_expr(expr.operand, scope)
            if expr.op == "&":
                if not expr.operand.is_lvalue and not isinstance(sub_t, FunctionType):
                    self._error("Cannot take address of non-lvalue expression", expr.span, BugSeverity.MEDIUM)
                t = PointerType(sub_t)
            elif expr.op == "*":
                if isinstance(sub_t, PointerType):
                    t = sub_t.pointee
                    expr.is_lvalue = True
                elif isinstance(sub_t, ArrayType):
                    t = sub_t.element
                    expr.is_lvalue = True
                else:
                    self._error(f"Indirection requires pointer operand (got {sub_t})", expr.span)
                    t = self.types.i32_t
            elif expr.op == "!":
                t = self.types.i32_t
            elif expr.op in ("pre++", "pre--", "post++", "post--"):
                t = sub_t
            else:
                t = sub_t
            expr.resolved_type = t
            return t

        if isinstance(expr, IndexExpr):
            base_t = self._check_expr(expr.base, scope)
            idx_t = self._check_expr(expr.index, scope)
            if not idx_t.is_integer():
                self._error(f"Array subscript must be integer (got {idx_t})", expr.index.span)
            if isinstance(base_t, PointerType):
                t = base_t.pointee
            elif isinstance(base_t, ArrayType):
                t = base_t.element
            else:
                self._error(f"Subscripted value is neither array nor pointer (got {base_t})", expr.span)
                t = self.types.i32_t
            expr.resolved_type = t
            expr.is_lvalue = True
            return t

        if isinstance(expr, MemberExpr):
            base_t = self._check_expr(expr.base, scope)
            agg_t = base_t
            if expr.is_arrow:
                if isinstance(base_t, PointerType):
                    agg_t = base_t.pointee
                else:
                    self._error(f"Member reference type {base_t} is not a pointer", expr.span)
            if isinstance(agg_t, (StructType, UnionType)):
                fld = agg_t.get_field(expr.member)
                if fld is None:
                    self._error(f"No member named {expr.member!r} in {agg_t}", expr.span)
                    t = self.types.i32_t
                else:
                    t = fld.field_type
            else:
                self._error(f"Member access on non-struct/union type {agg_t}", expr.span)
                t = self.types.i32_t
            expr.resolved_type = t
            expr.is_lvalue = True
            return t

        if isinstance(expr, BinaryExpr):
            lt = self._check_expr(expr.lhs, scope)
            rt = self._check_expr(expr.rhs, scope)
            if expr.op == ",":
                expr.resolved_type = rt
                return rt
            if expr.op in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
                if not expr.lhs.is_lvalue:
                    self._error("Expression is not assignable (not an lvalue)", expr.lhs.span, BugSeverity.MEDIUM)
                expr.resolved_type = lt
                return lt
            if expr.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
                expr.resolved_type = self.types.i32_t
                return self.types.i32_t
            if expr.op in ("+", "-"):
                if isinstance(lt, (PointerType, ArrayType)) and rt.is_integer():
                    pt = lt if isinstance(lt, PointerType) else PointerType(lt.element)
                    expr.resolved_type = pt
                    return pt
                if expr.op == "+" and isinstance(rt, (PointerType, ArrayType)) and lt.is_integer():
                    pt = rt if isinstance(rt, PointerType) else PointerType(rt.element)
                    expr.resolved_type = pt
                    return pt
                if expr.op == "-" and isinstance(lt, (PointerType, ArrayType)) and isinstance(rt, (PointerType, ArrayType)):
                    expr.resolved_type = self.types.i64_t
                    return self.types.i64_t
            res = self.types.usual_arithmetic_conversion(lt, rt)
            expr.resolved_type = res
            return res

        if isinstance(expr, TernaryExpr):
            self._check_expr(expr.cond, scope)
            tt = self._check_expr(expr.then_expr, scope)
            ft = self._check_expr(expr.else_expr, scope)
            res = tt if tt == ft else (tt if isinstance(tt, PointerType) else self.types.usual_arithmetic_conversion(tt, ft))
            expr.resolved_type = res
            return res

        if isinstance(expr, CallExpr):
            callee_t = self._check_expr(expr.callee, scope)
            arg_types = [self._check_expr(a, scope) for a in expr.args]
            fn_type: Optional[FunctionType] = None
            if isinstance(callee_t, FunctionType):
                fn_type = callee_t
            elif isinstance(callee_t, PointerType) and isinstance(callee_t.pointee, FunctionType):
                fn_type = callee_t.pointee
            if fn_type is not None:
                if not fn_type.is_variadic and len(arg_types) != len(fn_type.param_types):
                    self._error(
                        f"Expected {len(fn_type.param_types)} arguments, got {len(arg_types)}",
                        expr.span,
                        BugSeverity.MEDIUM,
                    )
                expr.resolved_type = fn_type.return_type
                return fn_type.return_type
            expr.resolved_type = self.types.i32_t
            return self.types.i32_t

        expr.resolved_type = self.types.i32_t
        return self.types.i32_t
