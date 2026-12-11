"""Typed Abstract Syntax Tree (AST) nodes for the SysC systems language."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from ..core.source import SourceSpan
from ..core.types import Type


@dataclass
class ASTNode:
    span: SourceSpan


# --- Expressions ---


@dataclass
class Expr(ASTNode):
    resolved_type: Optional[Type] = field(default=None, init=False, repr=False)
    is_lvalue: bool = field(default=False, init=False, repr=False)


@dataclass
class LiteralExpr(Expr):
    value: Any
    kind: str  # "int" | "float" | "bool" | "char" | "string" | "null"
    is_unsigned: bool = False
    bit_width: int = 32


@dataclass
class IdentExpr(Expr):
    name: str


@dataclass
class UnaryExpr(Expr):
    op: str  # "-", "+", "!", "~", "*", "&", "pre++", "pre--", "post++", "post--"
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str
    lhs: Expr
    rhs: Expr


@dataclass
class TernaryExpr(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr


@dataclass
class CastExpr(Expr):
    target_type: Type
    expr: Expr


@dataclass
class SizeofExpr(Expr):
    target_type: Optional[Type] = None
    target_expr: Optional[Expr] = None


@dataclass
class CallExpr(Expr):
    callee: Expr
    args: List[Expr]


@dataclass
class MemberExpr(Expr):
    base: Expr
    member: str
    is_arrow: bool = False


@dataclass
class IndexExpr(Expr):
    base: Expr
    index: Expr


@dataclass
class InitListExpr(Expr):
    elements: List[Expr]
    field_names: List[Optional[str]] = field(default_factory=list)


# --- Statements ---


@dataclass
class Stmt(ASTNode):
    pass


@dataclass
class BlockStmt(Stmt):
    items: List[ASTNode]  # Stmt or VarDecl


@dataclass
class EmptyStmt(Stmt):
    pass


@dataclass
class ExprStmt(Stmt):
    expr: Expr


@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_branch: Stmt
    else_branch: Optional[Stmt] = None


@dataclass
class WhileStmt(Stmt):
    cond: Expr
    body: Stmt


@dataclass
class DoWhileStmt(Stmt):
    body: Stmt
    cond: Expr


@dataclass
class ForStmt(Stmt):
    init: Optional[ASTNode]  # VarDecl or Expr or None
    cond: Optional[Expr]
    step: Optional[Expr]
    body: Stmt


@dataclass
class SwitchCase(ASTNode):
    value: Optional[Expr]  # None represents default
    stmts: List[Stmt]


@dataclass
class SwitchStmt(Stmt):
    cond: Expr
    body: BlockStmt


@dataclass
class CaseStmt(Stmt):
    value: Optional[Expr]  # None for default
    stmt: Stmt


@dataclass
class LabelStmt(Stmt):
    label: str
    stmt: Stmt


@dataclass
class GotoStmt(Stmt):
    label: str


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class ReturnStmt(Stmt):
    value: Optional[Expr] = None


# --- Declarations ---


@dataclass
class Decl(ASTNode):
    name: str


@dataclass
class VarDecl(Decl):
    var_type: Type
    initializer: Optional[Expr] = None
    is_static: bool = False
    is_extern: bool = False
    is_const: bool = False


@dataclass
class ParamDecl(Decl):
    param_type: Type


@dataclass
class StructFieldDecl(ASTNode):
    name: str
    field_type: Type


@dataclass
class StructDecl(Decl):
    fields: Optional[List[StructFieldDecl]]
    is_union: bool = False


@dataclass
class EnumeratorDecl(ASTNode):
    name: str
    value_expr: Optional[Expr] = None
    resolved_value: int = 0


@dataclass
class EnumDecl(Decl):
    enumerators: List[EnumeratorDecl]


@dataclass
class TypedefDecl(Decl):
    target_type: Type


@dataclass
class FunctionDecl(Decl):
    return_type: Type
    params: List[ParamDecl]
    body: Optional[BlockStmt] = None
    is_variadic: bool = False
    is_static: bool = False


@dataclass
class TranslationUnit(ASTNode):
    decls: List[Decl] = field(default_factory=list)
