"""Exact C/SysC Lexical Analyzer preserving mapped source spans."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..core.diagnostics import BugCategory, BugSeverity, Confidence, Diagnostic, EngineSource
from ..core.source import SourceLocation, SourceSpan
from .tokens import KEYWORDS, Token, TokenKind


class Lexer:
    """Scans preprocessed SysC text into Tokens with original SourceSpan mapping."""

    _THREE_CHAR_OPS = {
        "...": TokenKind.ELLIPSIS,
        "<<=": TokenKind.SHL_ASSIGN,
        ">>=": TokenKind.SHR_ASSIGN,
    }
    _TWO_CHAR_OPS = {
        "->": TokenKind.ARROW,
        "++": TokenKind.PLUS_PLUS,
        "--": TokenKind.MINUS_MINUS,
        "<<": TokenKind.SHL,
        ">>": TokenKind.SHR,
        "&&": TokenKind.AMP_AMP,
        "||": TokenKind.PIPE_PIPE,
        "==": TokenKind.EQ_EQ,
        "!=": TokenKind.BANG_EQ,
        "<=": TokenKind.LE,
        ">=": TokenKind.GE,
        "+=": TokenKind.PLUS_ASSIGN,
        "-=": TokenKind.MINUS_ASSIGN,
        "*=": TokenKind.STAR_ASSIGN,
        "/=": TokenKind.SLASH_ASSIGN,
        "%=": TokenKind.PERCENT_ASSIGN,
        "&=": TokenKind.AMP_ASSIGN,
        "|=": TokenKind.PIPE_ASSIGN,
        "^=": TokenKind.CARET_ASSIGN,
    }
    _ONE_CHAR_OPS = {
        "(": TokenKind.LPAREN,
        ")": TokenKind.RPAREN,
        "{": TokenKind.LBRACE,
        "}": TokenKind.RBRACE,
        "[": TokenKind.LBRACKET,
        "]": TokenKind.RBRACKET,
        ";": TokenKind.SEMI,
        ",": TokenKind.COMMA,
        ".": TokenKind.DOT,
        "?": TokenKind.QUESTION,
        ":": TokenKind.COLON,
        "+": TokenKind.PLUS,
        "-": TokenKind.MINUS,
        "*": TokenKind.STAR,
        "/": TokenKind.SLASH,
        "%": TokenKind.PERCENT,
        "&": TokenKind.AMP,
        "|": TokenKind.PIPE,
        "^": TokenKind.CARET,
        "~": TokenKind.TILDE,
        "!": TokenKind.BANG,
        "<": TokenKind.LT,
        ">": TokenKind.GT,
        "=": TokenKind.ASSIGN,
    }

    def __init__(
        self,
        text: str,
        file_id: str = "<input>",
        line_map: Optional[List[Tuple[str, int]]] = None,
    ) -> None:
        self.text = text
        self.file_id = file_id
        self.line_map = line_map
        self.pos = 0
        self.line = 1
        self.col = 1
        self.n = len(text)
        self.diagnostics: List[Diagnostic] = []

    def _mapped_loc(self, line: int, col: int, offset: int) -> SourceLocation:
        if self.line_map and 1 <= line <= len(self.line_map):
            orig_file, orig_line = self.line_map[line - 1]
            return SourceLocation(orig_file, orig_line, col, offset)
        return SourceLocation(self.file_id, line, col, offset)

    def _cur_loc(self) -> SourceLocation:
        return self._mapped_loc(self.line, self.col, self.pos)

    def _advance(self, count: int = 1) -> str:
        taken = self.text[self.pos:self.pos + count]
        for ch in taken:
            if ch == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
            self.pos += 1
        return taken

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.text[idx] if idx < self.n else ""

    def _error(self, msg: str, start: SourceLocation) -> None:
        self.diagnostics.append(
            Diagnostic(
                category=BugCategory.SYNTAX_ERROR,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.FRONTEND,
                message=msg,
                span=SourceSpan(start, self._cur_loc()),
            )
        )

    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while self.pos < self.n:
            ch = self._peek()
            if ch.isspace():
                self._advance()
                continue
            if ch == "/" and self._peek(1) == "/":
                while self.pos < self.n and self._peek() != "\n":
                    self._advance()
                continue
            if ch == "/" and self._peek(1) == "*":
                start = self._cur_loc()
                self._advance(2)
                closed = False
                while self.pos < self.n:
                    if self._peek() == "*" and self._peek(1) == "/":
                        self._advance(2)
                        closed = True
                        break
                    self._advance()
                if not closed:
                    self._error("Unterminated block comment", start)
                continue

            start = self._cur_loc()
            if ch.isalpha() or ch == "_":
                tokens.append(self._scan_ident(start))
            elif ch.isdigit() or (ch == "." and self._peek(1).isdigit()):
                tokens.append(self._scan_number(start))
            elif ch == '"':
                tokens.append(self._scan_string(start))
            elif ch == "'":
                tokens.append(self._scan_char(start))
            else:
                tok3 = self.text[self.pos:self.pos + 3]
                if tok3 in self._THREE_CHAR_OPS:
                    self._advance(3)
                    tokens.append(Token(self._THREE_CHAR_OPS[tok3], tok3, SourceSpan(start, self._cur_loc())))
                    continue
                tok2 = self.text[self.pos:self.pos + 2]
                if tok2 in self._TWO_CHAR_OPS:
                    self._advance(2)
                    tokens.append(Token(self._TWO_CHAR_OPS[tok2], tok2, SourceSpan(start, self._cur_loc())))
                    continue
                if ch in self._ONE_CHAR_OPS:
                    self._advance(1)
                    tokens.append(Token(self._ONE_CHAR_OPS[ch], ch, SourceSpan(start, self._cur_loc())))
                    continue
                self._advance(1)
                self._error(f"Unexpected character {ch!r}", start)

        eof_loc = self._cur_loc()
        tokens.append(Token(TokenKind.EOF, "", SourceSpan(eof_loc, eof_loc)))
        return tokens

    def _scan_ident(self, start: SourceLocation) -> Token:
        begin = self.pos
        while self.pos < self.n and (self._peek().isalnum() or self._peek() == "_"):
            self._advance()
        lexeme = self.text[begin:self.pos]
        kind = KEYWORDS.get(lexeme, TokenKind.IDENT)
        lit_val: object = None
        if kind == TokenKind.KW_TRUE:
            lit_val = True
        elif kind == TokenKind.KW_FALSE:
            lit_val = False
        return Token(kind, lexeme, SourceSpan(start, self._cur_loc()), literal_value=lit_val)

    def _scan_number(self, start: SourceLocation) -> Token:
        begin = self.pos
        is_float = False
        base = 10
        if self._peek() == "0" and self._peek(1) in ("x", "X"):
            base = 16
            self._advance(2)
            while self._peek() in "0123456789abcdefABCDEF_":
                self._advance()
        elif self._peek() == "0" and self._peek(1) in ("b", "B"):
            base = 2
            self._advance(2)
            while self._peek() in "01_":
                self._advance()
        else:
            while self._peek().isdigit():
                self._advance()
            if self._peek() == "." and (self._peek(1).isdigit() or self.pos > begin):
                is_float = True
                self._advance()
                while self._peek().isdigit():
                    self._advance()
            if self._peek() in ("e", "E"):
                is_float = True
                self._advance()
                if self._peek() in ("+", "-"):
                    self._advance()
                while self._peek().isdigit():
                    self._advance()

        if is_float:
            if self._peek() in ("f", "F", "l", "L"):
                self._advance()
            lexeme = self.text[begin:self.pos]
            clean = lexeme.rstrip("fFlL")
            try:
                fval = float(clean)
            except ValueError:
                self._error(f"Invalid float literal {lexeme!r}", start)
                fval = 0.0
            return Token(TokenKind.FLOAT_LIT, lexeme, SourceSpan(start, self._cur_loc()), literal_value=fval)

        suffix_start = self.pos
        while self._peek() in ("u", "U", "l", "L"):
            self._advance()
        lexeme = self.text[begin:self.pos]
        digits = self.text[begin:suffix_start].replace("_", "")
        suffix = self.text[suffix_start:self.pos].lower()
        is_unsigned = "u" in suffix
        width = 64 if "l" in suffix else 32
        try:
            if base == 10 and digits.startswith("0") and len(digits) > 1:
                val = int(digits, 8)
            else:
                val = int(digits, base)
        except ValueError:
            self._error(f"Invalid integer literal {lexeme!r}", start)
            val = 0
        return Token(
            TokenKind.INT_LIT,
            lexeme,
            SourceSpan(start, self._cur_loc()),
            literal_value=val,
            is_unsigned=is_unsigned,
            bit_width_hint=width,
        )

    def _scan_escape(self) -> str:
        ch = self._advance(1)
        escapes = {
            "n": "\n",
            "t": "\t",
            "r": "\r",
            "0": "\0",
            "\\": "\\",
            "'": "'",
            '"': '"',
            "a": "\a",
            "b": "\b",
            "f": "\f",
            "v": "\v",
        }
        if ch in escapes:
            return escapes[ch]
        if ch == "x":
            hex_digits = ""
            for _ in range(2):
                if self._peek() in "0123456789abcdefABCDEF":
                    hex_digits += self._advance(1)
            return chr(int(hex_digits, 16)) if hex_digits else "x"
        if ch in "01234567":
            oct_digits = ch
            for _ in range(2):
                if self._peek() in "01234567":
                    oct_digits += self._advance(1)
            return chr(int(oct_digits, 8) & 0xFF)
        return ch

    def _scan_string(self, start: SourceLocation) -> Token:
        begin = self.pos
        self._advance(1)
        chars: List[str] = []
        closed = False
        while self.pos < self.n:
            ch = self._peek()
            if ch == '"':
                self._advance(1)
                closed = True
                break
            if ch == "\n":
                break
            if ch == "\\":
                self._advance(1)
                chars.append(self._scan_escape())
            else:
                chars.append(self._advance(1))
        if not closed:
            self._error("Unterminated string literal", start)
        return Token(
            TokenKind.STRING_LIT,
            self.text[begin:self.pos],
            SourceSpan(start, self._cur_loc()),
            literal_value="".join(chars),
        )

    def _scan_char(self, start: SourceLocation) -> Token:
        begin = self.pos
        self._advance(1)
        val = 0
        if self.pos < self.n and self._peek() != "'":
            if self._peek() == "\\":
                self._advance(1)
                val = ord(self._scan_escape())
            else:
                val = ord(self._advance(1))
        if self._peek() == "'":
            self._advance(1)
        else:
            self._error("Unterminated character literal", start)
        return Token(
            TokenKind.CHAR_LIT,
            self.text[begin:self.pos],
            SourceSpan(start, self._cur_loc()),
            literal_value=val,
        )
