"""C/SysC Preprocessor with virtual standard headers, macros, and conditional evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ..core.config import FrontendConfig
from ..core.diagnostics import BugCategory, BugSeverity, Confidence, Diagnostic, EngineSource
from ..core.source import SourceLocation, SourceManager, SourceSpan


VIRTUAL_HEADERS: Dict[str, str] = {
    "stdbool.h": """
#define bool _Bool
#define true 1
#define false 0
#define __bool_true_false_are_defined 1
""",
    "stddef.h": """
#ifndef NULL
#define NULL ((void*)0)
#endif
typedef unsigned long size_t;
typedef long ptrdiff_t;
""",
    "stdint.h": """
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;
typedef long intptr_t;
typedef unsigned long uintptr_t;
#define INT8_MIN (-128)
#define INT8_MAX 127
#define UINT8_MAX 255
#define INT16_MIN (-32768)
#define INT16_MAX 32767
#define UINT16_MAX 65535
#define INT32_MIN (-2147483647 - 1)
#define INT32_MAX 2147483647
#define UINT32_MAX 4294967295U
#define INT64_MAX 9223372036854775807L
#define SIZE_MAX 18446744073709551615UL
""",
    "limits.h": """
#define CHAR_BIT 8
#define INT_MIN (-2147483647 - 1)
#define INT_MAX 2147483647
#define UINT_MAX 4294967295U
#define LONG_MAX 9223372036854775807L
""",
    "stdlib.h": """
#ifndef NULL
#define NULL ((void*)0)
#endif
typedef unsigned long size_t;
void* malloc(size_t size);
void* calloc(size_t nmemb, size_t size);
void* realloc(void* ptr, size_t size);
void* aligned_alloc(size_t alignment, size_t size);
void free(void* ptr);
void abort(void);
void exit(int status);
""",
    "string.h": """
typedef unsigned long size_t;
void* memcpy(void* dest, const void* src, size_t n);
void* memmove(void* dest, const void* src, size_t n);
void* memset(void* s, int c, size_t n);
int memcmp(const void* s1, const void* s2, size_t n);
size_t strlen(const char* s);
""",
    "stdio.h": """
typedef unsigned long size_t;
int printf(const char* fmt, ...);
int fprintf(void* stream, const char* fmt, ...);
""",
    "assert.h": """
void __VERIFIER_assert(int cond);
#define assert(expr) __VERIFIER_assert((expr) ? 1 : 0)
""",
    "pthread.h": """
#ifndef PTHREAD_MUTEX_INITIALIZER
#define PTHREAD_MUTEX_INITIALIZER 0
#endif
#ifndef PTHREAD_COND_INITIALIZER
#define PTHREAD_COND_INITIALIZER 0
#endif
#ifndef PTHREAD_RWLOCK_INITIALIZER
#define PTHREAD_RWLOCK_INITIALIZER 0
#endif
int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start_routine)(void*), void* arg);
int pthread_join(pthread_t thread, void** retval);
int pthread_detach(pthread_t thread);
void pthread_exit(void* retval);
int pthread_mutex_init(pthread_mutex_t* mutex, const pthread_mutexattr_t* attr);
int pthread_mutex_destroy(pthread_mutex_t* mutex);
int pthread_mutex_lock(pthread_mutex_t* mutex);
int pthread_mutex_trylock(pthread_mutex_t* mutex);
int pthread_mutex_unlock(pthread_mutex_t* mutex);
int pthread_rwlock_init(pthread_rwlock_t* rwlock, const void* attr);
int pthread_rwlock_destroy(pthread_rwlock_t* rwlock);
int pthread_rwlock_rdlock(pthread_rwlock_t* rwlock);
int pthread_rwlock_wrlock(pthread_rwlock_t* rwlock);
int pthread_rwlock_tryrdlock(pthread_rwlock_t* rwlock);
int pthread_rwlock_trywrlock(pthread_rwlock_t* rwlock);
int pthread_rwlock_unlock(pthread_rwlock_t* rwlock);
int pthread_spin_init(pthread_spinlock_t* lock, int pshared);
int pthread_spin_destroy(pthread_spinlock_t* lock);
int pthread_spin_lock(pthread_spinlock_t* lock);
int pthread_spin_trylock(pthread_spinlock_t* lock);
int pthread_spin_unlock(pthread_spinlock_t* lock);
int pthread_cond_init(pthread_cond_t* cond, const pthread_condattr_t* attr);
int pthread_cond_destroy(pthread_cond_t* cond);
int pthread_cond_wait(pthread_cond_t* cond, pthread_mutex_t* mutex);
int pthread_cond_signal(pthread_cond_t* cond);
int pthread_cond_broadcast(pthread_cond_t* cond);
int pthread_barrier_init(pthread_barrier_t* barrier, const void* attr, unsigned int count);
int pthread_barrier_wait(pthread_barrier_t* barrier);
""",
    "semaphore.h": """
int sem_init(sem_t* sem, int pshared, unsigned int value);
int sem_wait(sem_t* sem);
int sem_trywait(sem_t* sem);
int sem_post(sem_t* sem);
int sem_destroy(sem_t* sem);
""",
    "stdatomic.h": """
#define memory_order_relaxed 0
#define memory_order_consume 1
#define memory_order_acquire 2
#define memory_order_release 3
#define memory_order_acq_rel 4
#define memory_order_seq_cst 5
void atomic_thread_fence(int order);
int atomic_load(const volatile atomic_int* obj);
int atomic_load_explicit(const volatile atomic_int* obj, int order);
void atomic_store(volatile atomic_int* obj, int desired);
void atomic_store_explicit(volatile atomic_int* obj, int desired, int order);
int atomic_fetch_add(volatile atomic_int* obj, int arg);
int atomic_fetch_sub(volatile atomic_int* obj, int arg);
int atomic_exchange(volatile atomic_int* obj, int desired);
int atomic_compare_exchange_strong(volatile atomic_int* obj, int* expected, int desired);
""",
    "verifier.h": """
void __VERIFIER_assert(int cond);
void __VERIFIER_assume(int cond);
int __VERIFIER_nondet_int(void);
unsigned int __VERIFIER_nondet_uint(void);
bool __VERIFIER_nondet_bool(void);
long __VERIFIER_nondet_long(void);
void __VERIFIER_atomic_begin(void);
void __VERIFIER_atomic_end(void);
""",
}


@dataclass
class MacroDef:
    name: str
    params: Optional[List[str]]  # None for object-like macro
    is_variadic: bool
    body: str


@dataclass
class ConditionalFrame:
    parent_active: bool
    branch_taken: bool
    currently_active: bool
    saw_else: bool = False


@dataclass
class PreprocessResult:
    source_text: str
    line_map: List[Tuple[str, int]]  # 1-based line_map[output_line - 1] = (file_id, orig_line)
    diagnostics: List[Diagnostic] = field(default_factory=list)


class Preprocessor:
    """Preprocessor supporting macros, conditionals, virtual headers, and line mapping."""

    _IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

    def __init__(self, config: FrontendConfig, source_manager: SourceManager) -> None:
        self.config = config
        self.source_manager = source_manager
        self.macros: Dict[str, MacroDef] = {}
        self.diagnostics: List[Diagnostic] = []
        self._included_once: Set[str] = set()
        self._load_predefined()

    def _load_predefined(self) -> None:
        for name, val in self.config.predefined_macros.items():
            self.macros[name] = MacroDef(name=name, params=None, is_variadic=False, body=val)

    def _add_diag(self, severity: BugSeverity, msg: str, file_id: str, line: int) -> None:
        loc = SourceLocation(file_id, max(1, line), 1)
        self.diagnostics.append(
            Diagnostic(
                category=BugCategory.PREPROCESSOR_ERROR,
                severity=severity,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.FRONTEND,
                message=msg,
                span=SourceSpan(loc, loc),
            )
        )

    def preprocess(self, file_id: str, content: Optional[str] = None) -> PreprocessResult:
        if content is None:
            sf = self.source_manager.get_file(file_id)
            if sf is None:
                raise FileNotFoundError(f"Source file not registered: {file_id}")
            content = sf.content
        else:
            self.source_manager.add_file(file_id, content)

        out_lines: List[str] = []
        line_map: List[Tuple[str, int]] = []
        self._process_unit(file_id, content, out_lines, line_map, depth=0)
        return PreprocessResult(
            source_text="\n".join(out_lines),
            line_map=line_map,
            diagnostics=list(self.diagnostics),
        )

    @staticmethod
    def _strip_comments_and_splice(text: str) -> List[Tuple[int, str]]:
        """Strip C/C++ comments and splice backslash-continued lines while preserving original line numbers."""
        raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        # Step 1: physical line splicing
        logical_lines: List[Tuple[int, str]] = []
        i = 0
        while i < len(raw_lines):
            start_line = i + 1
            buf = raw_lines[i]
            while buf.endswith("\\") and i + 1 < len(raw_lines):
                i += 1
                buf = buf[:-1] + raw_lines[i]
            logical_lines.append((start_line, buf))
            i += 1

        # Step 2: strip comments across logical lines
        cleaned: List[Tuple[int, str]] = []
        in_block_comment = False
        for line_no, line in logical_lines:
            res: List[str] = []
            idx = 0
            n = len(line)
            in_string = False
            in_char = False
            while idx < n:
                ch = line[idx]
                nxt = line[idx + 1] if idx + 1 < n else ""
                if in_block_comment:
                    if ch == "*" and nxt == "/":
                        in_block_comment = False
                        res.append("  ")
                        idx += 2
                    else:
                        res.append(" ")
                        idx += 1
                    continue
                if in_string:
                    res.append(ch)
                    if ch == "\\" and idx + 1 < n:
                        res.append(line[idx + 1])
                        idx += 2
                        continue
                    if ch == '"':
                        in_string = False
                    idx += 1
                    continue
                if in_char:
                    res.append(ch)
                    if ch == "\\" and idx + 1 < n:
                        res.append(line[idx + 1])
                        idx += 2
                        continue
                    if ch == "'":
                        in_char = False
                    idx += 1
                    continue
                if ch == '"':
                    in_string = True
                    res.append(ch)
                    idx += 1
                elif ch == "'":
                    in_char = True
                    res.append(ch)
                    idx += 1
                elif ch == "/" and nxt == "/":
                    break
                elif ch == "/" and nxt == "*":
                    in_block_comment = True
                    res.append("  ")
                    idx += 2
                else:
                    res.append(ch)
                    idx += 1
            cleaned.append((line_no, "".join(res)))
        return cleaned

    def _process_unit(
        self,
        file_id: str,
        content: str,
        out_lines: List[str],
        line_map: List[Tuple[str, int]],
        depth: int,
    ) -> None:
        if depth > 32:
            self._add_diag(BugSeverity.HIGH, f"Include depth exceeded while including {file_id}", file_id, 1)
            return

        logical_lines = self._strip_comments_and_splice(content)
        cond_stack: List[ConditionalFrame] = []

        def is_active() -> bool:
            return all(frame.currently_active for frame in cond_stack)

        for orig_line, text in logical_lines:
            stripped = text.lstrip()
            if stripped.startswith("#"):
                directive_body = stripped[1:].strip()
                parts = directive_body.split(None, 1)
                cmd = parts[0] if parts else ""
                rest = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("ifdef", "ifndef"):
                    sym = rest.split()[0] if rest else ""
                    cond = sym in self.macros
                    if cmd == "ifndef":
                        cond = not cond
                    parent_ok = is_active()
                    cond_stack.append(
                        ConditionalFrame(
                            parent_active=parent_ok,
                            branch_taken=cond and parent_ok,
                            currently_active=cond and parent_ok,
                        )
                    )
                elif cmd == "if":
                    parent_ok = is_active()
                    cond = bool(self._eval_if_expr(rest, file_id, orig_line)) if parent_ok else False
                    cond_stack.append(
                        ConditionalFrame(
                            parent_active=parent_ok,
                            branch_taken=cond and parent_ok,
                            currently_active=cond and parent_ok,
                        )
                    )
                elif cmd == "elif":
                    if not cond_stack:
                        self._add_diag(BugSeverity.HIGH, "#elif without matching #if", file_id, orig_line)
                    else:
                        top = cond_stack[-1]
                        if top.saw_else:
                            self._add_diag(BugSeverity.HIGH, "#elif after #else", file_id, orig_line)
                        elif top.parent_active and not top.branch_taken:
                            cond = bool(self._eval_if_expr(rest, file_id, orig_line))
                            top.currently_active = cond
                            top.branch_taken = cond
                        else:
                            top.currently_active = False
                elif cmd == "else":
                    if not cond_stack:
                        self._add_diag(BugSeverity.HIGH, "#else without matching #if", file_id, orig_line)
                    else:
                        top = cond_stack[-1]
                        if top.saw_else:
                            self._add_diag(BugSeverity.HIGH, "Duplicate #else", file_id, orig_line)
                        top.saw_else = True
                        top.currently_active = top.parent_active and not top.branch_taken
                        top.branch_taken = True
                elif cmd == "endif":
                    if not cond_stack:
                        self._add_diag(BugSeverity.HIGH, "#endif without matching #if", file_id, orig_line)
                    else:
                        cond_stack.pop()
                elif not is_active():
                    pass
                elif cmd == "define":
                    self._handle_define(rest, file_id, orig_line)
                elif cmd == "undef":
                    sym = rest.split()[0] if rest else ""
                    self.macros.pop(sym, None)
                elif cmd == "include":
                    self._handle_include(rest, file_id, orig_line, out_lines, line_map, depth)
                elif cmd == "pragma":
                    if rest.strip() == "once":
                        self._included_once.add(file_id)
                elif cmd == "error":
                    self._add_diag(BugSeverity.HIGH, f"#error: {rest}", file_id, orig_line)
                # Preserve line numbers by emitting blank line
                out_lines.append("")
                line_map.append((file_id, orig_line))
                continue

            if not is_active():
                out_lines.append("")
                line_map.append((file_id, orig_line))
                continue

            expanded = self._expand_macros(text, set(), 0)
            # If macro expanded to multiple lines, keep mapping
            for sub in expanded.split("\n"):
                out_lines.append(sub)
                line_map.append((file_id, orig_line))

        if cond_stack:
            self._add_diag(BugSeverity.HIGH, "Unterminated #if/#ifdef directive", file_id, len(logical_lines) + 1)

    def _handle_define(self, rest: str, file_id: str, line_no: int) -> None:
        m = self._IDENT_RE.match(rest)
        if not m:
            self._add_diag(BugSeverity.HIGH, f"Invalid #define syntax: {rest}", file_id, line_no)
            return
        name = m.group(0)
        after = rest[m.end():]
        if after.startswith("("):
            close = after.find(")")
            if close == -1:
                self._add_diag(BugSeverity.HIGH, f"Unterminated macro parameter list in {name}", file_id, line_no)
                return
            param_raw = after[1:close].strip()
            params: List[str] = []
            is_variadic = False
            if param_raw:
                for p in param_raw.split(","):
                    ps = p.strip()
                    if ps == "...":
                        is_variadic = True
                    elif ps.endswith("..."):
                        is_variadic = True
                        params.append(ps[:-3].strip())
                    elif ps:
                        params.append(ps)
            body = after[close + 1:].strip()
            self.macros[name] = MacroDef(name=name, params=params, is_variadic=is_variadic, body=body)
        else:
            body = after.strip()
            self.macros[name] = MacroDef(name=name, params=None, is_variadic=False, body=body)

    def _handle_include(
        self,
        rest: str,
        file_id: str,
        line_no: int,
        out_lines: List[str],
        line_map: List[Tuple[str, int]],
        depth: int,
    ) -> None:
        target = rest.strip()
        is_system = False
        header_name = ""
        if target.startswith("<") and ">" in target:
            header_name = target[1:target.index(">")].strip()
            is_system = True
        elif target.startswith('"') and target.count('"') >= 2:
            second = target.index('"', 1)
            header_name = target[1:second].strip()
        else:
            self._add_diag(BugSeverity.HIGH, f"Malformed #include directive: {rest}", file_id, line_no)
            return

        if header_name in self._included_once:
            return

        # 1. Virtual builtin headers
        if header_name in VIRTUAL_HEADERS:
            self._included_once.add(f"<{header_name}>")
            self.source_manager.add_file(f"<{header_name}>", VIRTUAL_HEADERS[header_name])
            self._process_unit(f"<{header_name}>", VIRTUAL_HEADERS[header_name], out_lines, line_map, depth + 1)
            return

        # 2. Already loaded in SourceManager
        if self.source_manager.has_file(header_name):
            sf = self.source_manager.get_file(header_name)
            assert sf is not None
            self._process_unit(header_name, sf.content, out_lines, line_map, depth + 1)
            return

        # 3. Search disk paths if not strictly system-virtual
        search_dirs: List[Path] = []
        if not is_system:
            cur_sf = self.source_manager.get_file(file_id)
            if cur_sf and cur_sf.origin_path:
                search_dirs.append(Path(cur_sf.origin_path).parent)
        for inc_dir in self.config.include_paths:
            search_dirs.append(Path(inc_dir))

        for d in search_dirs:
            cand = d / header_name
            if cand.is_file():
                sf = self.source_manager.load_from_disk(cand, alias=header_name)
                self._process_unit(header_name, sf.content, out_lines, line_map, depth + 1)
                return

        if not is_system:
            self._add_diag(BugSeverity.MEDIUM, f"Included file not found: {header_name}", file_id, line_no)

    def _expand_macros(self, text: str, blue: Set[str], depth: int) -> str:
        if depth > self.config.max_macro_expansion_depth:
            return text
        out: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ('"', "'"):
                quote = ch
                j = i + 1
                while j < n:
                    if text[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if text[j] == quote:
                        j += 1
                        break
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if ch.isalpha() or ch == "_":
                m = self._IDENT_RE.match(text, i)
                assert m is not None
                ident = m.group(0)
                end = m.end()
                macro = self.macros.get(ident)
                if macro is None or ident in blue:
                    out.append(ident)
                    i = end
                    continue
                if macro.params is None:
                    expanded_body = self._expand_macros(macro.body, blue | {ident}, depth + 1)
                    out.append(expanded_body)
                    i = end
                    continue
                # Function-like macro: look ahead past whitespace for '('
                ws = end
                while ws < n and text[ws].isspace():
                    ws += 1
                if ws >= n or text[ws] != "(":
                    out.append(ident)
                    i = end
                    continue
                args, after_paren = self._parse_macro_args(text, ws)
                if args is None:
                    out.append(ident)
                    i = end
                    continue
                substituted = self._substitute_macro_body(macro, args, blue | {ident}, depth + 1)
                out.append(substituted)
                i = after_paren
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    @staticmethod
    def _parse_macro_args(text: str, open_paren_idx: int) -> Tuple[Optional[List[str]], int]:
        n = len(text)
        depth = 0
        args: List[str] = []
        cur: List[str] = []
        i = open_paren_idx + 1
        in_str = False
        in_chr = False
        while i < n:
            ch = text[i]
            if in_str:
                cur.append(ch)
                if ch == "\\" and i + 1 < n:
                    cur.append(text[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if in_chr:
                cur.append(ch)
                if ch == "\\" and i + 1 < n:
                    cur.append(text[i + 1])
                    i += 2
                    continue
                if ch == "'":
                    in_chr = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "'":
                in_chr = True
                cur.append(ch)
            elif ch == "(":
                depth += 1
                cur.append(ch)
            elif ch == ")":
                if depth == 0:
                    arg_str = "".join(cur).strip()
                    if args or arg_str:
                        args.append(arg_str)
                    return args, i + 1
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
            i += 1
        return None, open_paren_idx + 1

    def _substitute_macro_body(
        self, macro: MacroDef, args: List[str], blue: Set[str], depth: int
    ) -> str:
        assert macro.params is not None
        param_map: Dict[str, str] = {}
        for idx, pname in enumerate(macro.params):
            raw = args[idx] if idx < len(args) else ""
            param_map[pname] = self._expand_macros(raw, blue - {macro.name}, depth + 1)
        if macro.is_variadic:
            va = ", ".join(args[len(macro.params):])
            param_map["__VA_ARGS__"] = va

        body = macro.body
        # Handle #param stringification
        for pname, pval in param_map.items():
            body = re.sub(
                rf"#\s*{re.escape(pname)}\b",
                lambda _m, v=pval: '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"',
                body,
            )
        # Replace parameter identifiers
        def repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            return param_map.get(tok, tok)

        replaced = self._IDENT_RE.sub(repl, body)
        # Handle token pasting ##
        replaced = re.sub(r"\s*##\s*", "", replaced)
        return self._expand_macros(replaced, blue, depth + 1)

    def _eval_if_expr(self, expr: str, file_id: str, line_no: int) -> int:
        """Evaluate #if integer constant expression safely without eval()."""
        # Resolve defined(...) and defined IDENT first
        def repl_defined(m: re.Match[str]) -> str:
            sym = m.group(1) or m.group(2)
            return "1" if sym in self.macros else "0"

        pre = re.sub(
            r"\bdefined\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|([A-Za-z_][A-Za-z0-9_]*))",
            repl_defined,
            expr,
        )
        expanded = self._expand_macros(pre, set(), 0)
        # Remaining undefined identifiers evaluate to 0 per C standard
        expanded = self._IDENT_RE.sub(
            lambda m: "0" if not m.group(0)[0].isdigit() else m.group(0),
            expanded,
        )
        tokens = re.findall(
            r"0[xX][0-9a-fA-F]+[uUlL]*|0[bB][01]+[uUlL]*|\d+[uUlL]*|<<|>>|<=|>=|==|!=|&&|\|\||[()+\-*/%&|^~!<>?:]",
            expanded,
        )
        pos = 0

        def peek() -> Optional[str]:
            return tokens[pos] if pos < len(tokens) else None

        def consume() -> str:
            nonlocal pos
            t = tokens[pos]
            pos += 1
            return t

        def parse_ternary() -> int:
            cond = parse_or()
            if peek() == "?":
                consume()
                tval = parse_ternary()
                if peek() == ":":
                    consume()
                fval = parse_ternary()
                return tval if cond != 0 else fval
            return cond

        def parse_or() -> int:
            v = parse_and()
            while peek() == "||":
                consume()
                r = parse_and()
                v = 1 if (v != 0 or r != 0) else 0
            return v

        def parse_and() -> int:
            v = parse_bitor()
            while peek() == "&&":
                consume()
                r = parse_bitor()
                v = 1 if (v != 0 and r != 0) else 0
            return v

        def parse_bitor() -> int:
            v = parse_bitxor()
            while peek() == "|":
                consume()
                v |= parse_bitxor()
            return v

        def parse_bitxor() -> int:
            v = parse_bitand()
            while peek() == "^":
                consume()
                v ^= parse_bitand()
            return v

        def parse_bitand() -> int:
            v = parse_eq()
            while peek() == "&":
                consume()
                v &= parse_eq()
            return v

        def parse_eq() -> int:
            v = parse_rel()
            while peek() in ("==", "!="):
                op = consume()
                r = parse_rel()
                v = int(v == r) if op == "==" else int(v != r)
            return v

        def parse_rel() -> int:
            v = parse_shift()
            while peek() in ("<", "<=", ">", ">="):
                op = consume()
                r = parse_shift()
                if op == "<":
                    v = int(v < r)
                elif op == "<=":
                    v = int(v <= r)
                elif op == ">":
                    v = int(v > r)
                else:
                    v = int(v >= r)
            return v

        def parse_shift() -> int:
            v = parse_add()
            while peek() in ("<<", ">>"):
                op = consume()
                r = parse_add()
                v = (v << max(0, r)) if op == "<<" else (v >> max(0, r))
            return v

        def parse_add() -> int:
            v = parse_mul()
            while peek() in ("+", "-"):
                op = consume()
                r = parse_mul()
                v = (v + r) if op == "+" else (v - r)
            return v

        def parse_mul() -> int:
            v = parse_unary()
            while peek() in ("*", "/", "%"):
                op = consume()
                r = parse_unary()
                if op == "*":
                    v *= r
                elif r == 0:
                    self._add_diag(BugSeverity.LOW, "Division by zero in #if expression", file_id, line_no)
                    v = 0
                elif op == "/":
                    v = int(v / r)
                else:
                    v = v % r
            return v

        def parse_unary() -> int:
            tok = peek()
            if tok == "!":
                consume()
                return 1 if parse_unary() == 0 else 0
            if tok == "~":
                consume()
                return ~parse_unary()
            if tok == "-":
                consume()
                return -parse_unary()
            if tok == "+":
                consume()
                return +parse_unary()
            return parse_primary()

        def parse_primary() -> int:
            tok = peek()
            if tok == "(":
                consume()
                v = parse_ternary()
                if peek() == ")":
                    consume()
                return v
            if tok is not None:
                consume()
                clean = tok.rstrip("uUlL")
                try:
                    return int(clean, 0)
                except ValueError:
                    return 0
            return 0

        return parse_ternary() if tokens else 0
