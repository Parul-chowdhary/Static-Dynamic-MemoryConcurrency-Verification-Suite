"""Recursive-descent & Pratt parser for SysC with live typedef disambiguation."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

from ..core.diagnostics import BugCategory, BugSeverity, Confidence, Diagnostic, EngineSource
from ..core.source import SourceSpan
from ..core.types import (
    ArrayType,
    AtomicType,
    EnumType,
    FunctionType,
    IntType,
    PointerType,
    Qualifiers,
    StructField,
    StructType,
    Type,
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
    Decl,
    DoWhileStmt,
    EmptyStmt,
    EnumDecl,
    EnumeratorDecl,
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
    ParamDecl,
    ReturnStmt,
    SizeofExpr,
    Stmt,
    StructDecl,
    StructFieldDecl,
    SwitchStmt,
    TernaryExpr,
    TranslationUnit,
    TypedefDecl,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)
from .tokens import ASSIGN_OPERATORS, TYPE_QUALIFIER_TOKENS, TYPE_SPECIFIER_TOKENS, Token, TokenKind


class ParseError(Exception):
    """Internal exception used for parser synchronization recovery."""


class Parser:
    """Parses a token stream into a typed AST TranslationUnit."""

    def __init__(self, tokens: List[Token], type_registry: Optional[TypeRegistry] = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.types = type_registry or TypeRegistry()
        self.diagnostics: List[Diagnostic] = []
        self._anon_counter = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self._peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _check(self, kind: TokenKind) -> bool:
        return self._peek().kind == kind

    def _match(self, *kinds: TokenKind) -> Optional[Token]:
        if self._peek().kind in kinds:
            return self._advance()
        return None

    def _expect(self, kind: TokenKind, msg: str) -> Token:
        tok = self._peek()
        if tok.kind == kind:
            return self._advance()
        self._error(f"{msg} (found {tok.lexeme or tok.kind.value!r})", tok.span)
        raise ParseError(msg)

    def _error(self, msg: str, span: SourceSpan) -> None:
        self.diagnostics.append(
            Diagnostic(
                category=BugCategory.SYNTAX_ERROR,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.FRONTEND,
                message=msg,
                span=span,
            )
        )

    def _synchronize_stmt(self) -> None:
        while not self._check(TokenKind.EOF):
            if self._check(TokenKind.SEMI):
                self._advance()
                return
            if self._check(TokenKind.RBRACE):
                return
            self._advance()

    def _synchronize_top(self) -> None:
        while not self._check(TokenKind.EOF):
            if self._check(TokenKind.SEMI):
                self._advance()
                return
            if self._check(TokenKind.RBRACE):
                self._advance()
                return
            self._advance()

    def parse_translation_unit(self) -> TranslationUnit:
        start_span = self._peek().span
        decls: List[Decl] = []
        while not self._check(TokenKind.EOF):
            if self._match(TokenKind.SEMI):
                continue
            try:
                decls.extend(self._parse_top_level_decl())
            except ParseError:
                self._synchronize_top()
        end_span = self._peek().span
        return TranslationUnit(span=start_span.merge(end_span), decls=decls)

    def _is_type_start(self, offset: int = 0) -> bool:
        tok = self._peek(offset)
        if tok.kind in TYPE_SPECIFIER_TOKENS or tok.kind in TYPE_QUALIFIER_TOKENS:
            return True
        if tok.kind == TokenKind.KW_TYPEDEF:
            return True
        if tok.kind == TokenKind.IDENT and self.types.resolve_typedef(tok.lexeme) is not None:
            return True
        return False

    def _parse_top_level_decl(self) -> List[Decl]:
        start = self._peek().span
        is_typedef = self._match(TokenKind.KW_TYPEDEF) is not None
        base_type, qualifiers, is_static, is_extern, extra_decls = self._parse_decl_specifiers()
        results: List[Decl] = list(extra_decls)

        # Standalone struct/union/enum declaration without declarator: `struct Node { int x; };`
        if self._match(TokenKind.SEMI):
            return results

        if is_typedef:
            while True:
                decl_type, name, _, _ = self._parse_declarator(base_type, allow_abstract=False)
                if name:
                    self.types.register_typedef(name, decl_type)
                    results.append(TypedefDecl(span=start.merge(self._peek().span), name=name, target_type=decl_type))
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.SEMI, "Expected ';' after typedef")
            return results

        # First declarator could be a function definition or declaration or variable(s)
        decl_type, name, param_decls, is_variadic = self._parse_declarator(base_type, allow_abstract=False)
        if isinstance(decl_type, FunctionType) and self._check(TokenKind.LBRACE):
            body = self._parse_block()
            fn_decl = FunctionDecl(
                span=start.merge(body.span),
                name=name or "<anon_fn>",
                return_type=decl_type.return_type,
                params=param_decls,
                body=body,
                is_variadic=is_variadic,
                is_static=is_static,
            )
            results.append(fn_decl)
            return results

        # Otherwise variable(s) or function prototype(s)
        first = True
        while True:
            if not first:
                decl_type, name, param_decls, is_variadic = self._parse_declarator(base_type, allow_abstract=False)
            first = False
            if isinstance(decl_type, FunctionType):
                results.append(
                    FunctionDecl(
                        span=start.merge(self._peek().span),
                        name=name or "<anon_fn>",
                        return_type=decl_type.return_type,
                        params=param_decls,
                        body=None,
                        is_variadic=is_variadic,
                        is_static=is_static,
                    )
                )
            else:
                init_expr: Optional[Expr] = None
                if self._match(TokenKind.ASSIGN):
                    init_expr = self._parse_initializer()
                results.append(
                    VarDecl(
                        span=start.merge(self._peek().span),
                        name=name or "<anon_var>",
                        var_type=decl_type,
                        initializer=init_expr,
                        is_static=is_static,
                        is_extern=is_extern,
                        is_const=qualifiers.is_const,
                    )
                )
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.SEMI, "Expected ';' after declaration")
        return results

    def _parse_decl_specifiers(self) -> Tuple[Type, Qualifiers, bool, bool, List[Decl]]:
        is_const = False
        is_volatile = False
        is_restrict = False
        is_static = False
        is_extern = False
        is_unsigned = False
        is_signed = False
        long_count = 0
        short_seen = False
        base_kind: Optional[str] = None
        resolved_custom: Optional[Type] = None
        extra_decls: List[Decl] = []

        while True:
            tok = self._peek()
            if tok.kind == TokenKind.KW_CONST:
                self._advance()
                is_const = True
            elif tok.kind == TokenKind.KW_VOLATILE:
                self._advance()
                is_volatile = True
            elif tok.kind == TokenKind.KW_RESTRICT:
                self._advance()
                is_restrict = True
            elif tok.kind == TokenKind.KW_STATIC:
                self._advance()
                is_static = True
            elif tok.kind == TokenKind.KW_EXTERN:
                self._advance()
                is_extern = True
            elif tok.kind == TokenKind.KW_INLINE:
                self._advance()
            elif tok.kind == TokenKind.KW_UNSIGNED:
                self._advance()
                is_unsigned = True
            elif tok.kind == TokenKind.KW_SIGNED:
                self._advance()
                is_signed = True
            elif tok.kind == TokenKind.KW_SHORT:
                self._advance()
                short_seen = True
            elif tok.kind == TokenKind.KW_LONG:
                self._advance()
                long_count += 1
            elif tok.kind in (TokenKind.KW_VOID, TokenKind.KW_BOOL, TokenKind.KW_UNDERSCORE_BOOL, TokenKind.KW_CHAR, TokenKind.KW_INT, TokenKind.KW_FLOAT, TokenKind.KW_DOUBLE):
                self._advance()
                base_kind = tok.lexeme
            elif tok.kind == TokenKind.KW_ATOMIC:
                self._advance()
                if self._match(TokenKind.LPAREN):
                    inner = self._parse_type_name()
                    self._expect(TokenKind.RPAREN, "Expected ')' after _Atomic(type)")
                    resolved_custom = AtomicType(inner)
                else:
                    # Handle `_Atomic int x;` style
                    inner_t, _, _, _, _ = self._parse_decl_specifiers()
                    resolved_custom = AtomicType(inner_t)
                    break
            elif tok.kind in (TokenKind.KW_STRUCT, TokenKind.KW_UNION):
                is_union = tok.kind == TokenKind.KW_UNION
                ty, sdecl = self._parse_struct_or_union(is_union)
                resolved_custom = ty
                if sdecl is not None:
                    extra_decls.append(sdecl)
                break
            elif tok.kind == TokenKind.KW_ENUM:
                ty, edecl = self._parse_enum()
                resolved_custom = ty
                if edecl is not None:
                    extra_decls.append(edecl)
                break
            elif tok.kind == TokenKind.IDENT and resolved_custom is None and base_kind is None and not (is_unsigned or is_signed or long_count or short_seen):
                td = self.types.resolve_typedef(tok.lexeme)
                if td is not None:
                    self._advance()
                    resolved_custom = td
                    break
                break
            else:
                break

        quals = Qualifiers(is_const=is_const, is_volatile=is_volatile, is_restrict=is_restrict)
        if resolved_custom is not None:
            return resolved_custom, quals, is_static, is_extern, extra_decls

        if base_kind == "void":
            return self.types.void_t, quals, is_static, is_extern, extra_decls
        if base_kind in ("bool", "_Bool"):
            return self.types.bool_t, quals, is_static, is_extern, extra_decls
        if base_kind == "float":
            return self.types.f32_t, quals, is_static, is_extern, extra_decls
        if base_kind == "double":
            return self.types.f64_t, quals, is_static, is_extern, extra_decls
        if base_kind == "char":
            return (self.types.uchar_t if is_unsigned else self.types.char_t), quals, is_static, is_extern, extra_decls
        if short_seen:
            return (self.types.u16_t if is_unsigned else self.types.i16_t), quals, is_static, is_extern, extra_decls
        if long_count >= 1:
            return (self.types.u64_t if is_unsigned else self.types.i64_t), quals, is_static, is_extern, extra_decls
        if is_unsigned:
            return self.types.u32_t, quals, is_static, is_extern, extra_decls
        if is_signed or base_kind == "int":
            return self.types.i32_t, quals, is_static, is_extern, extra_decls
        return self.types.i32_t, quals, is_static, is_extern, extra_decls

    def _parse_struct_or_union(self, is_union: bool) -> Tuple[Type, Optional[StructDecl]]:
        start = self._advance().span  # struct/union
        name = ""
        if self._check(TokenKind.IDENT):
            name = self._advance().lexeme
        else:
            self._anon_counter += 1
            name = f"__anon_{'union' if is_union else 'struct'}_{self._anon_counter}"

        tag_type = (
            self.types.get_or_create_union(name)
            if is_union
            else self.types.get_or_create_struct(name)
        )
        if not self._match(TokenKind.LBRACE):
            return tag_type, None

        fields: List[StructField] = []
        ast_fields: List[StructFieldDecl] = []
        while not self._check(TokenKind.RBRACE) and not self._check(TokenKind.EOF):
            f_start = self._peek().span
            f_base, _, _, _, _ = self._parse_decl_specifiers()
            while True:
                f_type, f_name, _, _ = self._parse_declarator(f_base, allow_abstract=False)
                if self._match(TokenKind.COLON):
                    # Optional bitfield width
                    self._parse_expr()
                fname = f_name or f"_field_{len(fields)}"
                fields.append(StructField(name=fname, field_type=f_type))
                ast_fields.append(StructFieldDecl(span=f_start.merge(self._peek().span), name=fname, field_type=f_type))
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.SEMI, "Expected ';' after struct/union field")

        end_tok = self._expect(TokenKind.RBRACE, "Expected '}' at end of struct/union")
        tag_type.fields = fields
        tag_type.is_complete = True
        tag_type.compute_layout(self.types.layout)
        return tag_type, StructDecl(span=start.merge(end_tok.span), name=name, fields=ast_fields, is_union=is_union)

    def _parse_enum(self) -> Tuple[EnumType, Optional[EnumDecl]]:
        start = self._advance().span  # enum
        if self._check(TokenKind.IDENT):
            name = self._advance().lexeme
        else:
            self._anon_counter += 1
            name = f"__anon_enum_{self._anon_counter}"
        enum_type = self.types.get_or_create_enum(name)
        if not self._match(TokenKind.LBRACE):
            return enum_type, None

        enumerators: List[EnumeratorDecl] = []
        next_val = 0
        while not self._check(TokenKind.RBRACE) and not self._check(TokenKind.EOF):
            tok = self._expect(TokenKind.IDENT, "Expected enumerator identifier")
            val_expr: Optional[Expr] = None
            if self._match(TokenKind.ASSIGN):
                val_expr = self._parse_assignment_expr()
                const_val = self._eval_const_int(val_expr)
                if const_val is not None:
                    next_val = const_val
            enum_type.enumerators[tok.lexeme] = next_val
            enumerators.append(
                EnumeratorDecl(span=tok.span, name=tok.lexeme, value_expr=val_expr, resolved_value=next_val)
            )
            next_val += 1
            if not self._match(TokenKind.COMMA):
                break
        end_tok = self._expect(TokenKind.RBRACE, "Expected '}' at end of enum")
        return enum_type, EnumDecl(span=start.merge(end_tok.span), name=name, enumerators=enumerators)

    def _parse_declarator(
        self, base_type: Type, allow_abstract: bool
    ) -> Tuple[Type, Optional[str], List[ParamDecl], bool]:
        cur_type = base_type
        while self._match(TokenKind.STAR):
            q_const = False
            q_volatile = False
            q_restrict = False
            while self._peek().kind in (TokenKind.KW_CONST, TokenKind.KW_VOLATILE, TokenKind.KW_RESTRICT):
                qk = self._advance().kind
                if qk == TokenKind.KW_CONST:
                    q_const = True
                elif qk == TokenKind.KW_VOLATILE:
                    q_volatile = True
                else:
                    q_restrict = True
            cur_type = PointerType(
                pointee=cur_type,
                qualifiers=Qualifiers(is_const=q_const, is_volatile=q_volatile, is_restrict=q_restrict),
            )

        name: Optional[str] = None
        param_decls: List[ParamDecl] = []
        is_variadic = False

        # Function pointer or grouped declarator: `void* (*start_routine)(void*)`
        if self._check(TokenKind.LPAREN) and self._peek(1).kind == TokenKind.STAR:
            self._advance()  # '('
            ptr_count = 0
            while self._match(TokenKind.STAR):
                ptr_count += 1
            if self._check(TokenKind.IDENT):
                name = self._advance().lexeme
            self._expect(TokenKind.RPAREN, "Expected ')' in grouped declarator")
            if self._match(TokenKind.LPAREN):
                param_decls, is_variadic = self._parse_param_list()
                fn_t = FunctionType(
                    return_type=cur_type,
                    param_types=tuple(p.param_type for p in param_decls),
                    is_variadic=is_variadic,
                )
                cur_type = fn_t
            for _ in range(ptr_count):
                cur_type = PointerType(cur_type)
            return cur_type, name, param_decls, is_variadic

        if self._check(TokenKind.IDENT):
            name = self._advance().lexeme
        elif not allow_abstract:
            # Tolerate missing name only in parameter contexts
            pass

        # Array suffixes and function parameter list suffixes
        arr_dims: List[Optional[int]] = []
        while True:
            if self._match(TokenKind.LBRACKET):
                length: Optional[int] = None
                if not self._check(TokenKind.RBRACKET):
                    dim_expr = self._parse_expr()
                    length = self._eval_const_int(dim_expr)
                self._expect(TokenKind.RBRACKET, "Expected ']' after array dimension")
                arr_dims.append(length)
            elif self._match(TokenKind.LPAREN):
                param_decls, is_variadic = self._parse_param_list()
                cur_type = FunctionType(
                    return_type=cur_type,
                    param_types=tuple(p.param_type for p in param_decls),
                    is_variadic=is_variadic,
                )
            else:
                break

        for dim in reversed(arr_dims):
            cur_type = ArrayType(element=cur_type, length=dim)
        return cur_type, name, param_decls, is_variadic

    def _parse_param_list(self) -> Tuple[List[ParamDecl], bool]:
        params: List[ParamDecl] = []
        is_variadic = False
        if self._match(TokenKind.RPAREN):
            return params, False
        # Handle `(void)`
        if self._check(TokenKind.KW_VOID) and self._peek(1).kind == TokenKind.RPAREN:
            self._advance()
            self._advance()
            return params, False

        while not self._check(TokenKind.EOF):
            if self._match(TokenKind.ELLIPSIS):
                is_variadic = True
                break
            p_start = self._peek().span
            base_t, _, _, _, _ = self._parse_decl_specifiers()
            p_type, p_name, _, _ = self._parse_declarator(base_t, allow_abstract=True)
            # C array-to-pointer decay in parameters
            if isinstance(p_type, ArrayType):
                p_type = PointerType(p_type.element)
            params.append(
                ParamDecl(
                    span=p_start.merge(self._peek().span),
                    name=p_name or f"_arg{len(params)}",
                    param_type=p_type,
                )
            )
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.RPAREN, "Expected ')' after parameter list")
        return params, is_variadic

    def _parse_type_name(self) -> Type:
        base_t, _, _, _, _ = self._parse_decl_specifiers()
        full_t, _, _, _ = self._parse_declarator(base_t, allow_abstract=True)
        return full_t

    def _parse_block(self) -> BlockStmt:
        start = self._expect(TokenKind.LBRACE, "Expected '{'").span
        items: List[ASTNode] = []
        while not self._check(TokenKind.RBRACE) and not self._check(TokenKind.EOF):
            if self._is_type_start():
                try:
                    items.extend(self._parse_local_var_decl())
                except ParseError:
                    self._synchronize_stmt()
            else:
                try:
                    items.append(self._parse_stmt())
                except ParseError:
                    self._synchronize_stmt()
        end = self._expect(TokenKind.RBRACE, "Expected '}'").span
        return BlockStmt(span=start.merge(end), items=items)

    def _parse_local_var_decl(self) -> List[Decl]:
        start = self._peek().span
        is_typedef = self._match(TokenKind.KW_TYPEDEF) is not None
        base_t, quals, is_static, is_extern, extras = self._parse_decl_specifiers()
        decls: List[Decl] = list(extras)
        if self._match(TokenKind.SEMI):
            return decls
        if is_typedef:
            while True:
                dt, name, _, _ = self._parse_declarator(base_t, allow_abstract=False)
                if name:
                    self.types.register_typedef(name, dt)
                    decls.append(TypedefDecl(span=start.merge(self._peek().span), name=name, target_type=dt))
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.SEMI, "Expected ';'")
            return decls
        while True:
            dt, name, _, _ = self._parse_declarator(base_t, allow_abstract=False)
            init_expr: Optional[Expr] = None
            if self._match(TokenKind.ASSIGN):
                init_expr = self._parse_initializer()
            decls.append(
                VarDecl(
                    span=start.merge(self._peek().span),
                    name=name or "_anon",
                    var_type=dt,
                    initializer=init_expr,
                    is_static=is_static,
                    is_extern=is_extern,
                    is_const=quals.is_const,
                )
            )
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.SEMI, "Expected ';' after local variable declaration")
        return decls

    def _parse_initializer(self) -> Expr:
        if self._match(TokenKind.LBRACE):
            start = self._peek(-1).span
            elems: List[Expr] = []
            field_names: List[Optional[str]] = []
            while not self._check(TokenKind.RBRACE) and not self._check(TokenKind.EOF):
                fname: Optional[str] = None
                if self._match(TokenKind.DOT):
                    ftok = self._expect(TokenKind.IDENT, "Expected field name in designated initializer")
                    fname = ftok.lexeme
                    self._expect(TokenKind.ASSIGN, "Expected '=' after field designator")
                elems.append(self._parse_initializer())
                field_names.append(fname)
                if not self._match(TokenKind.COMMA):
                    break
            end = self._expect(TokenKind.RBRACE, "Expected '}' at end of initializer list").span
            return InitListExpr(span=start.merge(end), elements=elems, field_names=field_names)
        return self._parse_assignment_expr()

    def _parse_stmt(self) -> Stmt:
        tok = self._peek()
        if tok.kind == TokenKind.SEMI:
            self._advance()
            return EmptyStmt(span=tok.span)
        if tok.kind == TokenKind.LBRACE:
            return self._parse_block()
        if tok.kind == TokenKind.KW_IF:
            return self._parse_if()
        if tok.kind == TokenKind.KW_WHILE:
            return self._parse_while()
        if tok.kind == TokenKind.KW_DO:
            return self._parse_do_while()
        if tok.kind == TokenKind.KW_FOR:
            return self._parse_for()
        if tok.kind == TokenKind.KW_SWITCH:
            return self._parse_switch()
        if tok.kind == TokenKind.KW_CASE:
            start = self._advance().span
            val = self._parse_expr()
            self._expect(TokenKind.COLON, "Expected ':' after case value")
            stmt = self._parse_stmt()
            return CaseStmt(span=start.merge(stmt.span), value=val, stmt=stmt)
        if tok.kind == TokenKind.KW_DEFAULT:
            start = self._advance().span
            self._expect(TokenKind.COLON, "Expected ':' after default")
            stmt = self._parse_stmt()
            return CaseStmt(span=start.merge(stmt.span), value=None, stmt=stmt)
        if tok.kind == TokenKind.KW_BREAK:
            t = self._advance()
            self._expect(TokenKind.SEMI, "Expected ';' after break")
            return BreakStmt(span=t.span)
        if tok.kind == TokenKind.KW_CONTINUE:
            t = self._advance()
            self._expect(TokenKind.SEMI, "Expected ';' after continue")
            return ContinueStmt(span=t.span)
        if tok.kind == TokenKind.KW_RETURN:
            start = self._advance().span
            val: Optional[Expr] = None
            if not self._check(TokenKind.SEMI):
                val = self._parse_expr()
            end = self._expect(TokenKind.SEMI, "Expected ';' after return").span
            return ReturnStmt(span=start.merge(end), value=val)
        if tok.kind == TokenKind.KW_GOTO:
            start = self._advance().span
            lbl = self._expect(TokenKind.IDENT, "Expected label name after goto")
            end = self._expect(TokenKind.SEMI, "Expected ';' after goto").span
            return GotoStmt(span=start.merge(end), label=lbl.lexeme)
        if tok.kind == TokenKind.IDENT and self._peek(1).kind == TokenKind.COLON:
            lbl = self._advance()
            self._advance()  # ':'
            inner = EmptyStmt(span=lbl.span) if self._check(TokenKind.RBRACE) else self._parse_stmt()
            return LabelStmt(span=lbl.span.merge(inner.span), label=lbl.lexeme, stmt=inner)

        expr = self._parse_expr()
        end = self._expect(TokenKind.SEMI, "Expected ';' after expression").span
        return ExprStmt(span=expr.span.merge(end), expr=expr)

    def _parse_if(self) -> IfStmt:
        start = self._advance().span
        self._expect(TokenKind.LPAREN, "Expected '(' after if")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, "Expected ')' after if condition")
        then_br = self._parse_stmt()
        else_br: Optional[Stmt] = None
        if self._match(TokenKind.KW_ELSE):
            else_br = self._parse_stmt()
        end = (else_br or then_br).span
        return IfStmt(span=start.merge(end), cond=cond, then_branch=then_br, else_branch=else_br)

    def _parse_while(self) -> WhileStmt:
        start = self._advance().span
        self._expect(TokenKind.LPAREN, "Expected '(' after while")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, "Expected ')' after while condition")
        body = self._parse_stmt()
        return WhileStmt(span=start.merge(body.span), cond=cond, body=body)

    def _parse_do_while(self) -> DoWhileStmt:
        start = self._advance().span
        body = self._parse_stmt()
        self._expect(TokenKind.KW_WHILE, "Expected 'while' after do body")
        self._expect(TokenKind.LPAREN, "Expected '(' after while")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, "Expected ')' after condition")
        end = self._expect(TokenKind.SEMI, "Expected ';' after do-while").span
        return DoWhileStmt(span=start.merge(end), body=body, cond=cond)

    def _parse_for(self) -> ForStmt:
        start = self._advance().span
        self._expect(TokenKind.LPAREN, "Expected '(' after for")
        init: Optional[ASTNode] = None
        if self._match(TokenKind.SEMI):
            init = None
        elif self._is_type_start():
            decls = self._parse_local_var_decl()
            init = decls[0] if len(decls) == 1 else BlockStmt(span=start, items=list(decls))
        else:
            init = self._parse_expr()
            self._expect(TokenKind.SEMI, "Expected ';' after for initializer")

        cond: Optional[Expr] = None
        if not self._check(TokenKind.SEMI):
            cond = self._parse_expr()
        self._expect(TokenKind.SEMI, "Expected ';' after for condition")

        step: Optional[Expr] = None
        if not self._check(TokenKind.RPAREN):
            step = self._parse_expr()
        self._expect(TokenKind.RPAREN, "Expected ')' after for clauses")
        body = self._parse_stmt()
        return ForStmt(span=start.merge(body.span), init=init, cond=cond, step=step, body=body)

    def _parse_switch(self) -> SwitchStmt:
        start = self._advance().span
        self._expect(TokenKind.LPAREN, "Expected '(' after switch")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, "Expected ')' after switch expression")
        body = self._parse_block()
        return SwitchStmt(span=start.merge(body.span), cond=cond, body=body)

    # --- Expressions ---

    def _parse_expr(self) -> Expr:
        expr = self._parse_assignment_expr()
        while self._match(TokenKind.COMMA):
            rhs = self._parse_assignment_expr()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=",", lhs=expr, rhs=rhs)
        return expr

    def _parse_assignment_expr(self) -> Expr:
        lhs = self._parse_ternary_expr()
        if self._peek().kind in ASSIGN_OPERATORS:
            op_tok = self._advance()
            rhs = self._parse_assignment_expr()
            return BinaryExpr(span=lhs.span.merge(rhs.span), op=op_tok.lexeme, lhs=lhs, rhs=rhs)
        return lhs

    def _parse_ternary_expr(self) -> Expr:
        cond = self._parse_logical_or()
        if self._match(TokenKind.QUESTION):
            t_expr = self._parse_expr()
            self._expect(TokenKind.COLON, "Expected ':' in ternary expression")
            f_expr = self._parse_ternary_expr()
            return TernaryExpr(span=cond.span.merge(f_expr.span), cond=cond, then_expr=t_expr, else_expr=f_expr)
        return cond

    def _parse_logical_or(self) -> Expr:
        expr = self._parse_logical_and()
        while self._match(TokenKind.PIPE_PIPE):
            rhs = self._parse_logical_and()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op="||", lhs=expr, rhs=rhs)
        return expr

    def _parse_logical_and(self) -> Expr:
        expr = self._parse_bitor()
        while self._match(TokenKind.AMP_AMP):
            rhs = self._parse_bitor()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op="&&", lhs=expr, rhs=rhs)
        return expr

    def _parse_bitor(self) -> Expr:
        expr = self._parse_bitxor()
        while self._match(TokenKind.PIPE):
            rhs = self._parse_bitxor()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op="|", lhs=expr, rhs=rhs)
        return expr

    def _parse_bitxor(self) -> Expr:
        expr = self._parse_bitand()
        while self._match(TokenKind.CARET):
            rhs = self._parse_bitand()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op="^", lhs=expr, rhs=rhs)
        return expr

    def _parse_bitand(self) -> Expr:
        expr = self._parse_equality()
        while self._match(TokenKind.AMP):
            rhs = self._parse_equality()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op="&", lhs=expr, rhs=rhs)
        return expr

    def _parse_equality(self) -> Expr:
        expr = self._parse_relational()
        while self._peek().kind in (TokenKind.EQ_EQ, TokenKind.BANG_EQ):
            op = self._advance().lexeme
            rhs = self._parse_relational()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=op, lhs=expr, rhs=rhs)
        return expr

    def _parse_relational(self) -> Expr:
        expr = self._parse_shift()
        while self._peek().kind in (TokenKind.LT, TokenKind.LE, TokenKind.GT, TokenKind.GE):
            op = self._advance().lexeme
            rhs = self._parse_shift()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=op, lhs=expr, rhs=rhs)
        return expr

    def _parse_shift(self) -> Expr:
        expr = self._parse_additive()
        while self._peek().kind in (TokenKind.SHL, TokenKind.SHR):
            op = self._advance().lexeme
            rhs = self._parse_additive()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=op, lhs=expr, rhs=rhs)
        return expr

    def _parse_additive(self) -> Expr:
        expr = self._parse_multiplicative()
        while self._peek().kind in (TokenKind.PLUS, TokenKind.MINUS):
            op = self._advance().lexeme
            rhs = self._parse_multiplicative()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=op, lhs=expr, rhs=rhs)
        return expr

    def _parse_multiplicative(self) -> Expr:
        expr = self._parse_cast_or_unary()
        while self._peek().kind in (TokenKind.STAR, TokenKind.SLASH, TokenKind.PERCENT):
            op = self._advance().lexeme
            rhs = self._parse_cast_or_unary()
            expr = BinaryExpr(span=expr.span.merge(rhs.span), op=op, lhs=expr, rhs=rhs)
        return expr

    def _parse_cast_or_unary(self) -> Expr:
        # Check for `(Type) expr`
        if self._check(TokenKind.LPAREN) and self._is_type_start(offset=1):
            start = self._advance().span
            target_t = self._parse_type_name()
            self._expect(TokenKind.RPAREN, "Expected ')' after cast type")
            if self._check(TokenKind.LBRACE):
                # Compound literal `(Type){ ... }`
                init = self._parse_initializer()
                return CastExpr(span=start.merge(init.span), target_type=target_t, expr=init)
            operand = self._parse_cast_or_unary()
            return CastExpr(span=start.merge(operand.span), target_type=target_t, expr=operand)
        return self._parse_unary()

    def _parse_unary(self) -> Expr:
        tok = self._peek()
        if tok.kind == TokenKind.KW_SIZEOF:
            start = self._advance().span
            if self._check(TokenKind.LPAREN) and self._is_type_start(offset=1):
                self._advance()
                target_t = self._parse_type_name()
                end = self._expect(TokenKind.RPAREN, "Expected ')' after sizeof(type)").span
                return SizeofExpr(span=start.merge(end), target_type=target_t)
            target_e = self._parse_unary()
            return SizeofExpr(span=start.merge(target_e.span), target_expr=target_e)

        if tok.kind in (TokenKind.PLUS_PLUS, TokenKind.MINUS_MINUS):
            self._advance()
            op = "pre++" if tok.kind == TokenKind.PLUS_PLUS else "pre--"
            operand = self._parse_unary()
            return UnaryExpr(span=tok.span.merge(operand.span), op=op, operand=operand)

        if tok.kind in (TokenKind.PLUS, TokenKind.MINUS, TokenKind.BANG, TokenKind.TILDE, TokenKind.STAR, TokenKind.AMP):
            self._advance()
            operand = self._parse_cast_or_unary()
            return UnaryExpr(span=tok.span.merge(operand.span), op=tok.lexeme, operand=operand)

        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self._match(TokenKind.LPAREN):
                args: List[Expr] = []
                if not self._check(TokenKind.RPAREN):
                    while True:
                        args.append(self._parse_assignment_expr())
                        if not self._match(TokenKind.COMMA):
                            break
                end = self._expect(TokenKind.RPAREN, "Expected ')' after function arguments").span
                expr = CallExpr(span=expr.span.merge(end), callee=expr, args=args)
            elif self._match(TokenKind.LBRACKET):
                idx = self._parse_expr()
                end = self._expect(TokenKind.RBRACKET, "Expected ']' after array index").span
                expr = IndexExpr(span=expr.span.merge(end), base=expr, index=idx)
            elif self._match(TokenKind.DOT):
                fld = self._expect(TokenKind.IDENT, "Expected member identifier after '.'")
                expr = MemberExpr(span=expr.span.merge(fld.span), base=expr, member=fld.lexeme, is_arrow=False)
            elif self._match(TokenKind.ARROW):
                fld = self._expect(TokenKind.IDENT, "Expected member identifier after '->'")
                expr = MemberExpr(span=expr.span.merge(fld.span), base=expr, member=fld.lexeme, is_arrow=True)
            elif self._peek().kind in (TokenKind.PLUS_PLUS, TokenKind.MINUS_MINUS):
                tok = self._advance()
                op = "post++" if tok.kind == TokenKind.PLUS_PLUS else "post--"
                expr = UnaryExpr(span=expr.span.merge(tok.span), op=op, operand=expr)
            else:
                break
        return expr

    def _parse_primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == TokenKind.INT_LIT:
            self._advance()
            return LiteralExpr(
                span=tok.span,
                value=tok.literal_value,
                kind="int",
                is_unsigned=tok.is_unsigned,
                bit_width=tok.bit_width_hint,
            )
        if tok.kind == TokenKind.FLOAT_LIT:
            self._advance()
            return LiteralExpr(span=tok.span, value=tok.literal_value, kind="float")
        if tok.kind == TokenKind.CHAR_LIT:
            self._advance()
            return LiteralExpr(span=tok.span, value=tok.literal_value, kind="char", bit_width=8)
        if tok.kind in (TokenKind.KW_TRUE, TokenKind.KW_FALSE):
            self._advance()
            return LiteralExpr(span=tok.span, value=bool(tok.literal_value), kind="bool", bit_width=1)
        if tok.kind == TokenKind.STRING_LIT:
            start = tok.span
            parts: List[str] = []
            end = start
            while self._check(TokenKind.STRING_LIT):
                s = self._advance()
                parts.append(str(s.literal_value or ""))
                end = s.span
            return LiteralExpr(span=start.merge(end), value="".join(parts), kind="string")
        if tok.kind == TokenKind.IDENT:
            self._advance()
            return IdentExpr(span=tok.span, name=tok.lexeme)
        if self._match(TokenKind.LPAREN):
            expr = self._parse_expr()
            self._expect(TokenKind.RPAREN, "Expected ')' after parenthesized expression")
            return expr
        self._error(f"Unexpected token in expression: {tok.lexeme or tok.kind.value!r}", tok.span)
        raise ParseError("Expected expression")

    def _eval_const_int(self, expr: Expr) -> Optional[int]:
        if isinstance(expr, LiteralExpr) and expr.kind in ("int", "char", "bool"):
            return int(expr.value)
        if isinstance(expr, UnaryExpr):
            v = self._eval_const_int(expr.operand)
            if v is None:
                return None
            if expr.op == "-":
                return -v
            if expr.op == "+":
                return +v
            if expr.op == "~":
                return ~v
            if expr.op == "!":
                return 0 if v else 1
        if isinstance(expr, BinaryExpr):
            l = self._eval_const_int(expr.lhs)
            r = self._eval_const_int(expr.rhs)
            if l is None or r is None:
                return None
            ops = {
                "+": lambda a, b: a + b,
                "-": lambda a, b: a - b,
                "*": lambda a, b: a * b,
                "<<": lambda a, b: a << b,
                ">>": lambda a, b: a >> b,
                "&": lambda a, b: a & b,
                "|": lambda a, b: a | b,
                "^": lambda a, b: a ^ b,
            }
            if expr.op in ops:
                return ops[expr.op](l, r)
        return None
