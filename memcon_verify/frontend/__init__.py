"""Compiler Frontend package: Preprocessor, Lexer, Parser, Sema, and Custom SSA IR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..core.config import FrontendConfig
from ..core.diagnostics import Diagnostic
from ..core.source import SourceManager
from ..core.types import TypeRegistry
from .ast import TranslationUnit
from .ast_visitor import ASTPrettyPrinter, ASTVisitor, ComplexityVisitor, FunctionMetrics
from .ir import IRModule, IRPrinter, IRVerifier
from .ir_builder import IRBuilder
from .ir_parser import IRParseError, IRTextParser
from .ir_passes import LoopInfoPass, PassManager
from .lexer import Lexer
from .parser import Parser
from .points_to_prepass import AbstractLocation, AndersenPointsToAnalyzer, MemoryRegionKind, PointsToResult
from .preprocessor import Preprocessor
from .sema import SemanticAnalyzer


@dataclass
class CompileResult:
    module: IRModule
    ast: TranslationUnit
    diagnostics: List[Diagnostic] = field(default_factory=list)
    ir_verification_errors: List[str] = field(default_factory=list)
    source_manager: SourceManager = field(default_factory=SourceManager)

    @property
    def ok(self) -> bool:
        return len(self.diagnostics) == 0 and len(self.ir_verification_errors) == 0


def compile_source(
    source_code: str,
    file_id: str = "input.c",
    config: Optional[FrontendConfig] = None,
    source_manager: Optional[SourceManager] = None,
) -> CompileResult:
    """Compile SysC source text all the way to verified SSA IR."""
    cfg = config or FrontendConfig()
    sm = source_manager or SourceManager()
    sm.add_file(file_id, source_code)

    diagnostics: List[Diagnostic] = []
    if cfg.enable_preprocessor:
        pp = Preprocessor(cfg, sm)
        pp_res = pp.preprocess(file_id, source_code)
        diagnostics.extend(pp_res.diagnostics)
        lex_text = pp_res.source_text
        line_map = pp_res.line_map
    else:
        lex_text = source_code
        line_map = None

    lexer = Lexer(lex_text, file_id=file_id, line_map=line_map)
    tokens = lexer.tokenize()
    diagnostics.extend(lexer.diagnostics)

    types = TypeRegistry()
    parser = Parser(tokens, type_registry=types)
    tu = parser.parse_translation_unit()
    diagnostics.extend(parser.diagnostics)

    sema = SemanticAnalyzer(types)
    sema_diags = sema.analyze(tu)
    diagnostics.extend(sema_diags)

    builder = IRBuilder(module_name=file_id, type_registry=types)
    module = builder.build(tu)

    if cfg.run_ir_optimizations:
        PassManager.run_default_pipeline(module)

    ir_errors = IRVerifier.verify_module(module)
    return CompileResult(
        module=module,
        ast=tu,
        diagnostics=diagnostics,
        ir_verification_errors=ir_errors,
        source_manager=sm,
    )


__all__ = [
    "ASTPrettyPrinter",
    "ASTVisitor",
    "AbstractLocation",
    "AndersenPointsToAnalyzer",
    "CompileResult",
    "ComplexityVisitor",
    "FunctionMetrics",
    "IRBuilder",
    "IRModule",
    "IRParseError",
    "IRPrinter",
    "IRTextParser",
    "IRVerifier",
    "Lexer",
    "LoopInfoPass",
    "MemoryRegionKind",
    "Parser",
    "PassManager",
    "PointsToResult",
    "Preprocessor",
    "SemanticAnalyzer",
    "compile_source",
]
