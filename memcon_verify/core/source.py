"""Source file management, locations, spans, and code snippet rendering."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True, order=True)
class SourceLocation:
    """Represents a 1-based line and column location within a source file."""

    file_id: str
    line: int
    column: int
    offset: int = 0

    def __str__(self) -> str:
        return f"{self.file_id}:{self.line}:{self.column}"

    def is_valid(self) -> bool:
        return self.line >= 1 and self.column >= 1 and bool(self.file_id)

    def advance(self, ch: str) -> SourceLocation:
        if ch == "\n":
            return SourceLocation(self.file_id, self.line + 1, 1, self.offset + 1)
        return SourceLocation(self.file_id, self.line, self.column + 1, self.offset + 1)


@dataclass(frozen=True)
class SourceSpan:
    """Represents a contiguous half-open range [start, end) in a source file."""

    start: SourceLocation
    end: SourceLocation
    macro_expansion_site: Optional[SourceLocation] = None

    @classmethod
    def synthetic(cls, tag: str = "<synthetic>") -> SourceSpan:
        loc = SourceLocation(tag, 1, 1, 0)
        return cls(loc, loc)

    @classmethod
    def from_point(cls, loc: SourceLocation) -> SourceSpan:
        return cls(loc, loc)

    @property
    def file_id(self) -> str:
        return self.start.file_id

    @property
    def is_synthetic(self) -> bool:
        return self.start.file_id.startswith("<") and not self.start.file_id.startswith("<memory")

    def merge(self, other: SourceSpan) -> SourceSpan:
        if self.file_id != other.file_id:
            return self
        start = self.start if self.start <= other.start else other.start
        end = self.end if self.end >= other.end else other.end
        return SourceSpan(start, end, self.macro_expansion_site or other.macro_expansion_site)

    def with_macro_site(self, site: SourceLocation) -> SourceSpan:
        return SourceSpan(self.start, self.end, site)

    def contains(self, loc: SourceLocation) -> bool:
        if loc.file_id != self.file_id:
            return False
        return self.start <= loc <= self.end

    def format_short(self) -> str:
        if self.start.line == self.end.line:
            return f"{self.file_id}:{self.start.line}:{self.start.column}-{self.end.column}"
        return f"{self.file_id}:{self.start.line}:{self.start.column}-{self.end.line}:{self.end.column}"

    def __str__(self) -> str:
        base = self.format_short()
        if self.macro_expansion_site is not None:
            return f"{base} (expanded from {self.macro_expansion_site})"
        return base


class SourceFile:
    """In-memory representation of a source file with fast line/offset mapping."""

    def __init__(self, file_id: str, content: str, origin_path: Optional[str] = None) -> None:
        self.file_id = file_id
        self.origin_path = origin_path or file_id
        # Normalize CRLF to LF for deterministic offset/column accounting
        self.content = content.replace("\r\n", "\n").replace("\r", "\n")
        self._line_starts: List[int] = [0]
        for idx, ch in enumerate(self.content):
            if ch == "\n":
                self._line_starts.append(idx + 1)
        self._lines: List[str] = self.content.split("\n")

    @property
    def line_count(self) -> int:
        return len(self._lines)

    def get_line(self, line_no: int) -> str:
        if 1 <= line_no <= len(self._lines):
            return self._lines[line_no - 1]
        return ""

    def get_lines(self, start_line: int, end_line: int) -> List[Tuple[int, str]]:
        lo = max(1, start_line)
        hi = min(len(self._lines), end_line)
        return [(ln, self._lines[ln - 1]) for ln in range(lo, hi + 1)]

    def offset_to_location(self, offset: int) -> SourceLocation:
        clamped = max(0, min(offset, len(self.content)))
        line_idx = bisect_right(self._line_starts, clamped) - 1
        line_start = self._line_starts[line_idx]
        return SourceLocation(
            file_id=self.file_id,
            line=line_idx + 1,
            column=(clamped - line_start) + 1,
            offset=clamped,
        )

    def location_to_offset(self, line: int, column: int) -> int:
        if line < 1:
            return 0
        if line > len(self._line_starts):
            return len(self.content)
        line_start = self._line_starts[line - 1]
        line_len = len(self._lines[line - 1])
        col_offset = max(0, min(column - 1, line_len))
        return line_start + col_offset

    def slice_span(self, span: SourceSpan) -> str:
        if span.file_id != self.file_id:
            return ""
        start_off = span.start.offset or self.location_to_offset(span.start.line, span.start.column)
        end_off = span.end.offset or self.location_to_offset(span.end.line, span.end.column)
        if end_off < start_off:
            return ""
        return self.content[start_off:end_off]

    def render_snippet(
        self,
        span: SourceSpan,
        context_before: int = 1,
        context_after: int = 1,
        label: str = "",
        use_color: bool = False,
    ) -> str:
        """Render an annotated source snippet with line numbers and carets."""
        if span.file_id != self.file_id or span.start.line < 1:
            return ""

        lo = max(1, span.start.line - context_before)
        hi = min(len(self._lines), span.end.line + context_after)
        width = len(str(hi))
        gutter_pad = " " * width

        c_blue = "\033[36m" if use_color else ""
        c_red = "\033[31;1m" if use_color else ""
        c_reset = "\033[0m" if use_color else ""

        out: List[str] = []
        out.append(f"{gutter_pad} {c_blue}-->{c_reset} {span.format_short()}")
        out.append(f"{gutter_pad} {c_blue}|{c_reset}")
        for ln in range(lo, hi + 1):
            text = self.get_line(ln)
            out.append(f"{c_blue}{ln:>{width}} |{c_reset} {text}")
            if span.start.line <= ln <= span.end.line:
                if span.start.line == span.end.line:
                    col_start = max(1, span.start.column)
                    col_end = max(col_start + 1, span.end.column)
                elif ln == span.start.line:
                    col_start = max(1, span.start.column)
                    col_end = max(col_start + 1, len(text) + 1)
                elif ln == span.end.line:
                    col_start = 1
                    col_end = max(2, span.end.column)
                else:
                    col_start = 1
                    col_end = max(2, len(text) + 1)
                indent = " " * (col_start - 1)
                carets = "^" * max(1, col_end - col_start)
                msg = f" {label}" if (label and ln == span.end.line) else ""
                out.append(f"{gutter_pad} {c_blue}|{c_reset} {indent}{c_red}{carets}{msg}{c_reset}")
        return "\n".join(out)


@dataclass
class SourceManager:
    """Registry managing all source files loaded during verification."""

    _files: Dict[str, SourceFile] = field(default_factory=dict)

    def add_file(self, file_id: str, content: str, origin_path: Optional[str] = None) -> SourceFile:
        sf = SourceFile(file_id=file_id, content=content, origin_path=origin_path)
        self._files[file_id] = sf
        return sf

    def load_from_disk(self, path: str | Path, alias: Optional[str] = None) -> SourceFile:
        p = Path(path)
        content = p.read_text(encoding="utf-8", errors="replace")
        file_id = alias or str(p)
        return self.add_file(file_id=file_id, content=content, origin_path=str(p.resolve()))

    def get_file(self, file_id: str) -> Optional[SourceFile]:
        return self._files.get(file_id)

    def has_file(self, file_id: str) -> bool:
        return file_id in self._files

    def all_files(self) -> Sequence[SourceFile]:
        return list(self._files.values())

    def render_span(
        self,
        span: SourceSpan,
        context_before: int = 1,
        context_after: int = 1,
        label: str = "",
        use_color: bool = False,
    ) -> str:
        sf = self._files.get(span.file_id)
        if sf is None:
            return f"  --> {span}"
        return sf.render_snippet(
            span=span,
            context_before=context_before,
            context_after=context_after,
            label=label,
            use_color=use_color,
        )
