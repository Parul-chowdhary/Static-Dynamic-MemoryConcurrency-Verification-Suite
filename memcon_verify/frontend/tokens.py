"""Lexical token definitions and C/SysC keyword tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet

from ..core.source import SourceSpan


class TokenKind(str, Enum):
    EOF = "EOF"
    IDENT = "IDENT"
    INT_LIT = "INT_LIT"
    FLOAT_LIT = "FLOAT_LIT"
    CHAR_LIT = "CHAR_LIT"
    STRING_LIT = "STRING_LIT"

    # Keywords - Types & Qualifiers
    KW_VOID = "void"
    KW_BOOL = "bool"
    KW_UNDERSCORE_BOOL = "_Bool"
    KW_CHAR = "char"
    KW_SHORT = "short"
    KW_INT = "int"
    KW_LONG = "long"
    KW_SIGNED = "signed"
    KW_UNSIGNED = "unsigned"
    KW_FLOAT = "float"
    KW_DOUBLE = "double"
    KW_STRUCT = "struct"
    KW_UNION = "union"
    KW_ENUM = "enum"
    KW_TYPEDEF = "typedef"
    KW_CONST = "const"
    KW_VOLATILE = "volatile"
    KW_RESTRICT = "restrict"
    KW_STATIC = "static"
    KW_EXTERN = "extern"
    KW_INLINE = "inline"
    KW_ATOMIC = "_Atomic"
    KW_SIZEOF = "sizeof"

    # Keywords - Control Flow
    KW_IF = "if"
    KW_ELSE = "else"
    KW_WHILE = "while"
    KW_DO = "do"
    KW_FOR = "for"
    KW_SWITCH = "switch"
    KW_CASE = "case"
    KW_DEFAULT = "default"
    KW_BREAK = "break"
    KW_CONTINUE = "continue"
    KW_RETURN = "return"
    KW_GOTO = "goto"
    KW_TRUE = "true"
    KW_FALSE = "false"
    KW_NULL = "NULL"

    # Punctuation
    LPAREN = "("
    RPAREN = ")"
    LBRACE = "{"
    RBRACE = "}"
    LBRACKET = "["
    RBRACKET = "]"
    SEMI = ";"
    COMMA = ","
    DOT = "."
    ARROW = "->"
    ELLIPSIS = "..."
    QUESTION = "?"
    COLON = ":"

    # Operators
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    PERCENT = "%"
    PLUS_PLUS = "++"
    MINUS_MINUS = "--"
    AMP = "&"
    PIPE = "|"
    CARET = "^"
    TILDE = "~"
    BANG = "!"
    SHL = "<<"
    SHR = ">>"
    AMP_AMP = "&&"
    PIPE_PIPE = "||"
    EQ_EQ = "=="
    BANG_EQ = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    ASSIGN = "="
    PLUS_ASSIGN = "+="
    MINUS_ASSIGN = "-="
    STAR_ASSIGN = "*="
    SLASH_ASSIGN = "/="
    PERCENT_ASSIGN = "%="
    AMP_ASSIGN = "&="
    PIPE_ASSIGN = "|="
    CARET_ASSIGN = "^="
    SHL_ASSIGN = "<<="
    SHR_ASSIGN = ">>="


KEYWORDS = {
    "void": TokenKind.KW_VOID,
    "bool": TokenKind.KW_BOOL,
    "_Bool": TokenKind.KW_UNDERSCORE_BOOL,
    "char": TokenKind.KW_CHAR,
    "short": TokenKind.KW_SHORT,
    "int": TokenKind.KW_INT,
    "long": TokenKind.KW_LONG,
    "signed": TokenKind.KW_SIGNED,
    "unsigned": TokenKind.KW_UNSIGNED,
    "float": TokenKind.KW_FLOAT,
    "double": TokenKind.KW_DOUBLE,
    "struct": TokenKind.KW_STRUCT,
    "union": TokenKind.KW_UNION,
    "enum": TokenKind.KW_ENUM,
    "typedef": TokenKind.KW_TYPEDEF,
    "const": TokenKind.KW_CONST,
    "volatile": TokenKind.KW_VOLATILE,
    "restrict": TokenKind.KW_RESTRICT,
    "static": TokenKind.KW_STATIC,
    "extern": TokenKind.KW_EXTERN,
    "inline": TokenKind.KW_INLINE,
    "_Atomic": TokenKind.KW_ATOMIC,
    "sizeof": TokenKind.KW_SIZEOF,
    "if": TokenKind.KW_IF,
    "else": TokenKind.KW_ELSE,
    "while": TokenKind.KW_WHILE,
    "do": TokenKind.KW_DO,
    "for": TokenKind.KW_FOR,
    "switch": TokenKind.KW_SWITCH,
    "case": TokenKind.KW_CASE,
    "default": TokenKind.KW_DEFAULT,
    "break": TokenKind.KW_BREAK,
    "continue": TokenKind.KW_CONTINUE,
    "return": TokenKind.KW_RETURN,
    "goto": TokenKind.KW_GOTO,
    "true": TokenKind.KW_TRUE,
    "false": TokenKind.KW_FALSE,
}

TYPE_QUALIFIER_TOKENS: FrozenSet[TokenKind] = frozenset(
    {
        TokenKind.KW_CONST,
        TokenKind.KW_VOLATILE,
        TokenKind.KW_RESTRICT,
        TokenKind.KW_STATIC,
        TokenKind.KW_EXTERN,
        TokenKind.KW_INLINE,
    }
)

TYPE_SPECIFIER_TOKENS: FrozenSet[TokenKind] = frozenset(
    {
        TokenKind.KW_VOID,
        TokenKind.KW_BOOL,
        TokenKind.KW_UNDERSCORE_BOOL,
        TokenKind.KW_CHAR,
        TokenKind.KW_SHORT,
        TokenKind.KW_INT,
        TokenKind.KW_LONG,
        TokenKind.KW_SIGNED,
        TokenKind.KW_UNSIGNED,
        TokenKind.KW_FLOAT,
        TokenKind.KW_DOUBLE,
        TokenKind.KW_STRUCT,
        TokenKind.KW_UNION,
        TokenKind.KW_ENUM,
        TokenKind.KW_ATOMIC,
    }
)

ASSIGN_OPERATORS: FrozenSet[TokenKind] = frozenset(
    {
        TokenKind.ASSIGN,
        TokenKind.PLUS_ASSIGN,
        TokenKind.MINUS_ASSIGN,
        TokenKind.STAR_ASSIGN,
        TokenKind.SLASH_ASSIGN,
        TokenKind.PERCENT_ASSIGN,
        TokenKind.AMP_ASSIGN,
        TokenKind.PIPE_ASSIGN,
        TokenKind.CARET_ASSIGN,
        TokenKind.SHL_ASSIGN,
        TokenKind.SHR_ASSIGN,
    }
)


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    lexeme: str
    span: SourceSpan
    literal_value: object = None
    is_unsigned: bool = False
    bit_width_hint: int = 32

    def __str__(self) -> str:
        return f"{self.kind.value}({self.lexeme!r} @ {self.span.format_short()})"
