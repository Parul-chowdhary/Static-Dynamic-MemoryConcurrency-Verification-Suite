"""Command-line entrypoint for MemConVerify Static & Dynamic Verification Suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from ..core.config import AnalysisProfile, VerifierConfig
from ..core.source import SourceManager
from ..dynamic import DynamicVerifier, PCTScheduler, RoundRobinScheduler, RandomYieldScheduler
from ..frontend import IRPrinter, compile_source
from ..lock_graph import LockGraphAnalyzer
from ..pipeline import VerificationSuite
from ..reports import TerminalReporter
from ..symbolic import SymbolicExecutor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memcon_verify",
        description="MemConVerify: Static & Dynamic Memory & Concurrency Verification Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # verify
    p_ver = sub.add_parser("verify", help="Run full multi-engine static & dynamic verification")
    p_ver.add_argument("file", help="Path to SysC / C source file")
    p_ver.add_argument(
        "--profile",
        choices=[p.value for p in AnalysisProfile],
        default=AnalysisProfile.BALANCED.value,
        help="Verification depth/speed profile",
    )
    p_ver.add_argument("--no-abstract", action="store_true", help="Disable abstract interpretation")
    p_ver.add_argument("--no-symbolic", action="store_true", help="Disable symbolic execution")
    p_ver.add_argument("--no-lockgraph", action="store_true", help="Disable lock-graph analyzer")
    p_ver.add_argument("--no-dynamic", action="store_true", help="Disable dynamic IR VM & fuzzer")
    p_ver.add_argument("--json", dest="json_path", help="Write JSON report to file")
    p_ver.add_argument("--sarif", dest="sarif_path", help="Write SARIF 2.1.0 report to file")
    p_ver.add_argument("--html", dest="html_path", help="Write offline HTML report to file")
    p_ver.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    p_ver.add_argument("--fail-on-bug", action="store_true", help="Exit non-zero if any bug is found")

    # analyze (static only)
    p_ana = sub.add_parser("analyze", help="Run static Abstract Interpretation + Lock-Graph analysis")
    p_ana.add_argument("file", help="Path to SysC / C source file")
    p_ana.add_argument("--no-color", action="store_true")

    # symexec
    p_sym = sub.add_parser("symexec", help="Run custom DPLL(T) Symbolic Execution engine")
    p_sym.add_argument("file", help="Path to SysC / C source file")
    p_sym.add_argument(
        "--strategy",
        choices=["dfs", "bfs", "random_path", "coverage_guided", "bug_targeted"],
        default="coverage_guided",
    )
    p_sym.add_argument("--max-paths", type=int, default=256)
    p_sym.add_argument("--no-color", action="store_true")

    # lockgraph
    p_lg = sub.add_parser("lockgraph", help="Run Lock-Graph deadlock, hierarchy, and static race analysis")
    p_lg.add_argument("file", help="Path to SysC / C source file")
    p_lg.add_argument("--dot", action="store_true", help="Emit Graphviz DOT lock-order graph")
    p_lg.add_argument("--no-color", action="store_true")

    # run-dynamic
    p_dyn = sub.add_parser("run-dynamic", help="Execute compiled SSA IR in Dynamic Multi-Threaded VM")
    p_dyn.add_argument("file", help="Path to SysC / C source file")
    p_dyn.add_argument("--scheduler", choices=["rr", "random", "pct"], default="pct")
    p_dyn.add_argument("--runs", type=int, default=8)
    p_dyn.add_argument("--fuzz", type=int, default=16)
    p_dyn.add_argument("--no-color", action="store_true")

    # dump-ir
    p_ir = sub.add_parser("dump-ir", help="Compile source and print Custom SSA IR")
    p_ir.add_argument("file", help="Path to SysC / C source file")
    p_ir.add_argument("--no-opt", action="store_true", help="Skip SSA optimization passes")

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Run built-in systems verification benchmark suite")
    p_bm.add_argument(
        "--profile",
        choices=[p.value for p in AnalysisProfile],
        default=AnalysisProfile.BALANCED.value,
    )
    p_bm.add_argument("--html-dir", help="Optional directory to write per-benchmark HTML reports")

    # self-test
    sub.add_parser("self-test", help="Run quick multi-engine smoke verification")

    return parser


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = VerifierConfig.from_profile(AnalysisProfile(args.profile))
    if args.no_abstract:
        cfg.abstract_interp.enabled = False
    if args.no_symbolic:
        cfg.symbolic.enabled = False
    if args.no_lockgraph:
        cfg.lock_graph.enabled = False
    if args.no_dynamic:
        cfg.dynamic.enabled = False
    cfg.report.use_color = not args.no_color

    suite = VerificationSuite(cfg)
    res = suite.verify_file(args.file)
    print(res.render_terminal(use_color=not args.no_color))
    res.write_reports(
        json_path=args.json_path,
        sarif_path=args.sarif_path,
        html_path=args.html_path,
    )
    if args.fail_on_bug and not res.passed:
        return 2
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    cfg = VerifierConfig.from_profile(AnalysisProfile.BALANCED)
    cfg.symbolic.enabled = False
    cfg.dynamic.enabled = False
    res = VerificationSuite(cfg).verify_file(args.file)
    print(res.render_terminal(use_color=not args.no_color))
    return 0


def _cmd_symexec(args: argparse.Namespace) -> int:
    cfg = VerifierConfig.from_profile(AnalysisProfile.BALANCED)
    cfg.abstract_interp.enabled = False
    cfg.lock_graph.enabled = False
    cfg.dynamic.enabled = False
    cfg.symbolic.search_strategy = args.strategy
    cfg.symbolic.max_paths = args.max_paths
    res = VerificationSuite(cfg).verify_file(args.file)
    print(res.render_terminal(use_color=not args.no_color))
    return 0


def _cmd_lockgraph(args: argparse.Namespace) -> int:
    p = Path(args.file)
    sm = SourceManager()
    sf = sm.load_from_disk(p, alias=p.name)
    comp = compile_source(sf.content, file_id=p.name, source_manager=sm)
    lg_res = LockGraphAnalyzer().analyze(comp.module)
    if args.dot:
        print(lg_res.lock_graph.to_dot())
        return 0
    from ..core.config import ReportConfig

    print(
        TerminalReporter(ReportConfig(use_color=not args.no_color)).render(
            lg_res.diagnostics, sm, lg_res.metrics, module_name=p.name
        )
    )
    return 0


def _cmd_run_dynamic(args: argparse.Namespace) -> int:
    cfg = VerifierConfig.from_profile(AnalysisProfile.BALANCED)
    cfg.abstract_interp.enabled = False
    cfg.lock_graph.enabled = False
    cfg.symbolic.enabled = False
    cfg.dynamic.pct_num_runs = args.runs
    cfg.dynamic.fuzz_iterations = args.fuzz
    cfg.dynamic.scheduler_policy = args.scheduler
    res = VerificationSuite(cfg).verify_file(args.file)
    print(res.render_terminal(use_color=not args.no_color))
    return 0


def _cmd_dump_ir(args: argparse.Namespace) -> int:
    p = Path(args.file)
    src = p.read_text(encoding="utf-8", errors="replace")
    from ..core.config import FrontendConfig

    comp = compile_source(src, file_id=p.name, config=FrontendConfig(run_ir_optimizations=not args.no_opt))
    print(IRPrinter.print_module(comp.module))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from benchmarks import BENCHMARKS

    cfg = VerifierConfig.from_profile(AnalysisProfile(args.profile))
    suite = VerificationSuite(cfg)
    html_dir = Path(args.html_dir) if args.html_dir else None
    if html_dir:
        html_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'Benchmark':<28} {'Expected':<12} {'Found':<8} {'Status':<10} {'Time(s)':<8}")
    print("-" * 74)
    failures = 0
    for bm in BENCHMARKS:
        src = bm.load_source()
        res = suite.verify_source(src, file_id=bm.filename)
        found_cats = {d.category for d in res.diagnostics}
        if bm.expect_clean:
            ok = len(res.diagnostics) == 0
        else:
            ok = bm.expected_categories.issubset(found_cats)
        if not ok:
            failures += 1
        exp_str = "CLEAN" if bm.expect_clean else f"{len(bm.expected_categories)} cats"
        status = "PASS" if ok else "FAIL"
        print(
            f"{bm.name:<28} {exp_str:<12} {len(res.diagnostics):<8} {status:<10} "
            f"{res.metrics.total_duration_seconds:<8.3f}"
        )
        if html_dir:
            (html_dir / f"{bm.name}.html").write_text(res.render_html(), encoding="utf-8")
    return 1 if failures else 0


def _cmd_self_test() -> int:
    sample = """
#include <stdlib.h>
int main() {
    int* p = (int*)malloc(sizeof(int) * 2);
    p[0] = 10;
    return 0;
}
"""
    res = VerificationSuite.with_profile(AnalysisProfile.FAST).verify_source(sample, "self_test.c")
    cats = {d.category.value for d in res.diagnostics}
    print(f"Self-test complete: found={sorted(cats)} elapsed={res.metrics.total_duration_seconds:.3f}s")
    return 0 if "memory_leak" in cats else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "symexec":
        return _cmd_symexec(args)
    if args.command == "lockgraph":
        return _cmd_lockgraph(args)
    if args.command == "run-dynamic":
        return _cmd_run_dynamic(args)
    if args.command == "dump-ir":
        return _cmd_dump_ir(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "self-test":
        return _cmd_self_test()
    return 1


if __name__ == "__main__":
    sys.exit(main())
