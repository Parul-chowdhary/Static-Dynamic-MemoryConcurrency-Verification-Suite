"""AST Visitor, Pretty Printer, and Structural Metrics for SysC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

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


class ASTVisitor:
    """Generic double-dispatch style AST visitor."""

    def visit(self, node: ASTNode) -> Any:
        method = getattr(self, f"visit_{type(node).__name__}", self.generic_visit)
        return method(node)

    def generic_visit(self, node: ASTNode) -> Any:
        return None


@dataclass
class FunctionMetrics:
    name: str
    cyclomatic_complexity: int
    statement_count: int
    expression_count: int
    max_nesting_depth: int
    alloc_call_count: int
    free_call_count: int
    lock_call_count: int


class ComplexityVisitor(ASTVisitor):
    """Computes McCabe cyclomatic complexity and structural metrics per function."""

    _LOCK_CALLS = frozenset(
        {
            "pthread_mutex_lock",
            "pthread_mutex_trylock",
            "pthread_mutex_unlock",
            "pthread_rwlock_rdlock",
            "pthread_rwlock_wrlock",
            "pthread_rwlock_unlock",
            "pthread_spin_lock",
            "pthread_spin_unlock",
        }
    )

    def analyze_unit(self, tu: TranslationUnit) -> Dict[str, FunctionMetrics]:
        out: Dict[str, FunctionMetrics] = {}
        for decl in tu.decls:
            if isinstance(decl, FunctionDecl) and decl.body is not None:
                out[decl.name] = self.analyze_function(decl)
        return out

    def analyze_function(self, fn: FunctionDecl) -> FunctionMetrics:
        self._cc = 1
        self._stmts = 0
        self._exprs = 0
        self._max_depth = 0
        self._depth = 0
        self._allocs = 0
        self._frees = 0
        self._locks = 0
        if fn.body is not None:
            self.visit(fn.body)
        return FunctionMetrics(
            name=fn.name,
            cyclomatic_complexity=self._cc,
            statement_count=self._stmts,
            expression_count=self._exprs,
            max_nesting_depth=self._max_depth,
            alloc_call_count=self._allocs,
            free_call_count=self._frees,
            lock_call_count=self._locks,
        )

    def generic_visit(self, node: ASTNode) -> Any:
        if isinstance(node, BlockStmt):
            self._depth += 1
            self._max_depth = max(self._max_depth, self._depth)
            for item in node.items:
                self.visit(item)
            self._depth -= 1
        elif isinstance(node, IfStmt):
            self._stmts += 1
            self._cc += 1
            self.visit(node.cond)
            self.visit(node.then_branch)
            if node.else_branch:
                self.visit(node.else_branch)
        elif isinstance(node, (WhileStmt, DoWhileStmt)):
            self._stmts += 1
            self._cc += 1
            self.visit(node.cond)
            self.visit(node.body)
        elif isinstance(node, ForStmt):
            self._stmts += 1
            self._cc += 1
            if node.init:
                self.visit(node.init)
            if node.cond:
                self.visit(node.cond)
            if node.step:
                self.visit(node.step)
            self.visit(node.body)
        elif isinstance(node, SwitchStmt):
            self._stmts += 1
            self.visit(node.cond)
            self.visit(node.body)
        elif isinstance(node, CaseStmt):
            self._stmts += 1
            if node.value is not None:
                self._cc += 1
                self.visit(node.value)
            self.visit(node.stmt)
        elif isinstance(node, LabelStmt):
            self.visit(node.stmt)
        elif isinstance(node, ExprStmt):
            self._stmts += 1
            self.visit(node.expr)
        elif isinstance(node, ReturnStmt):
            self._stmts += 1
            if node.value:
                self.visit(node.value)
        elif isinstance(node, VarDecl):
            self._stmts += 1
            if node.initializer:
                self.visit(node.initializer)
        elif isinstance(node, Stmt):
            self._stmts += 1
        elif isinstance(node, Expr):
            self._exprs += 1
            if isinstance(node, BinaryExpr):
                if node.op in ("&&", "||"):
                    self._cc += 1
                self.visit(node.lhs)
                self.visit(node.rhs)
            elif isinstance(node, TernaryExpr):
                self._cc += 1
                self.visit(node.cond)
                self.visit(node.then_expr)
                self.visit(node.else_expr)
            elif isinstance(node, UnaryExpr):
                self.visit(node.operand)
            elif isinstance(node, CastExpr):
                self.visit(node.expr)
            elif isinstance(node, IndexExpr):
                self.visit(node.base)
                self.visit(node.index)
            elif isinstance(node, MemberExpr):
                self.visit(node.base)
            elif isinstance(node, InitListExpr):
                for e in node.elements:
                    self.visit(e)
            elif isinstance(node, CallExpr):
                self.visit(node.callee)
                if isinstance(node.callee, IdentExpr):
                    cname = node.callee.name
                    if cname in ("malloc", "calloc", "realloc", "aligned_alloc"):
                        self._allocs += 1
                    elif cname == "free":
                        self._frees += 1
                    elif cname in self._LOCK_CALLS:
                        self._locks += 1
                for a in node.args:
                    self.visit(a)


class ASTPrettyPrinter:
    """Renders a SysC AST back into formatted C source code."""

    def format_unit(self, tu: TranslationUnit) -> str:
        parts: List[str] = []
        for decl in tu.decls:
            parts.append(self.format_decl(decl, indent=0))
        return "\n".join(parts)

    def format_decl(self, decl: ASTNode, indent: int = 0) -> str:
        pad = "  " * indent
        if isinstance(decl, TypedefDecl):
            return f"{pad}typedef {decl.target_type.format_c()} {decl.name};"
        if isinstance(decl, StructDecl):
            kw = "union" if decl.is_union else "struct"
            if decl.fields is None:
                return f"{pad}{kw} {decl.name};"
            flds = "\n".join(f"{pad}  {f.field_type.format_c()} {f.name};" for f in decl.fields)
            return f"{pad}{kw} {decl.name} {{\n{flds}\n{pad}}};"
        if isinstance(decl, EnumDecl):
            items = ", ".join(f"{e.name} = {e.resolved_value}" for e in decl.enumerators)
            return f"{pad}enum {decl.name} {{ {items} }};"
        if isinstance(decl, VarDecl):
            qual = "static " if decl.is_static else ("extern " if decl.is_extern else "")
            init = f" = {self.format_expr(decl.initializer)}" if decl.initializer else ""
            return f"{pad}{qual}{decl.var_type.format_c()} {decl.name}{init};"
        if isinstance(decl, FunctionDecl):
            params = ", ".join(f"{p.param_type.format_c()} {p.name}" for p in decl.params)
            if decl.is_variadic:
                params = f"{params}, ..." if params else "..."
            sig = f"{pad}{'static ' if decl.is_static else ''}{decl.return_type.format_c()} {decl.name}({params})"
            if decl.body is None:
                return f"{sig};"
            return f"{sig} {self.format_stmt(decl.body, indent)}"
        return ""

    def format_stmt(self, stmt: ASTNode, indent: int) -> str:
        pad = "  " * indent
        if isinstance(stmt, BlockStmt):
            lines = ["{"]
            for item in stmt.items:
                if isinstance(item, (VarDecl, StructDecl, EnumDecl, TypedefDecl)):
                    lines.append(self.format_decl(item, indent + 1))
                else:
                    lines.append(self.format_stmt(item, indent + 1))
            lines.append(f"{pad}}}")
            return "\n".join(lines)
        if isinstance(stmt, EmptyStmt):
            return f"{pad};"
        if isinstance(stmt, ExprStmt):
            return f"{pad}{self.format_expr(stmt.expr)};"
        if isinstance(stmt, IfStmt):
            head = f"{pad}if ({self.format_expr(stmt.cond)}) {self.format_stmt(stmt.then_branch, indent)}"
            if stmt.else_branch:
                return f"{head}\n{pad}else {self.format_stmt(stmt.else_branch, indent)}"
            return head
        if isinstance(stmt, WhileStmt):
            return f"{pad}while ({self.format_expr(stmt.cond)}) {self.format_stmt(stmt.body, indent)}"
        if isinstance(stmt, DoWhileStmt):
            return f"{pad}do {self.format_stmt(stmt.body, indent)} while ({self.format_expr(stmt.cond)});"
        if isinstance(stmt, ForStmt):
            init_s = ""
            if isinstance(stmt.init, VarDecl):
                init_s = self.format_decl(stmt.init, 0).rstrip(";")
            elif isinstance(stmt.init, Expr):
                init_s = self.format_expr(stmt.init)
            cond_s = self.format_expr(stmt.cond) if stmt.cond else ""
            step_s = self.format_expr(stmt.step) if stmt.step else ""
            return f"{pad}for ({init_s}; {cond_s}; {step_s}) {self.format_stmt(stmt.body, indent)}"
        if isinstance(stmt, SwitchStmt):
            return f"{pad}switch ({self.format_expr(stmt.cond)}) {self.format_stmt(stmt.body, indent)}"
        if isinstance(stmt, CaseStmt):
            lbl = f"case {self.format_expr(stmt.value)}" if stmt.value else "default"
            return f"{pad}{lbl}:\n{self.format_stmt(stmt.stmt, indent + 1)}"
        if isinstance(stmt, LabelStmt):
            return f"{stmt.label}:\n{self.format_stmt(stmt.stmt, indent)}"
        if isinstance(stmt, GotoStmt):
            return f"{pad}goto {stmt.label};"
        if isinstance(stmt, BreakStmt):
            return f"{pad}break;"
        if isinstance(stmt, ContinueStmt):
            return f"{pad}continue;"
        if isinstance(stmt, ReturnStmt):
            val = f" {self.format_expr(stmt.value)}" if stmt.value else ""
            return f"{pad}return{val};"
        return f"{pad}/* unknown */"

    def format_expr(self, expr: Expr) -> str:
        if isinstance(expr, LiteralExpr):
            if expr.kind == "string":
                return f'"{expr.value}"'
            if expr.kind == "bool":
                return "true" if expr.value else "false"
            if expr.kind == "char":
                return repr(chr(expr.value))
            return str(expr.value)
        if isinstance(expr, IdentExpr):
            return expr.name
        if isinstance(expr, UnaryExpr):
            if expr.op.startswith("post"):
                return f"({self.format_expr(expr.operand)}{expr.op[4:]})"
            op = expr.op[3:] if expr.op.startswith("pre") else expr.op
            return f"({op}{self.format_expr(expr.operand)})"
        if isinstance(expr, BinaryExpr):
            return f"({self.format_expr(expr.lhs)} {expr.op} {self.format_expr(expr.rhs)})"
        if isinstance(expr, TernaryExpr):
            return f"({self.format_expr(expr.cond)} ? {self.format_expr(expr.then_expr)} : {self.format_expr(expr.else_expr)})"
        if isinstance(expr, CastExpr):
            return f"(({expr.target_type.format_c()}){self.format_expr(expr.expr)})"
        if isinstance(expr, SizeofExpr):
            inner = expr.target_type.format_c() if expr.target_type else (self.format_expr(expr.target_expr) if expr.target_expr else "int")
            return f"sizeof({inner})"
        if isinstance(expr, CallExpr):
            args = ", ".join(self.format_expr(a) for a in expr.args)
            return f"{self.format_expr(expr.callee)}({args})"
        if isinstance(expr, MemberExpr):
            op = "->" if expr.is_arrow else "."
            return f"({self.format_expr(expr.base)}{op}{expr.member})"
        if isinstance(expr, IndexExpr):
            return f"({self.format_expr(expr.base)}[{self.format_expr(expr.index)}])"
        if isinstance(expr, InitListExpr):
            elems = ", ".join(self.format_expr(e) for e in expr.elements)
            return f"{{{elems}}}"
        return "/* expr */"
