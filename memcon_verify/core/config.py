"""Configuration profiles and per-engine options for MemConVerify."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AnalysisProfile(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    THOROUGH = "thorough"
    SOUND = "sound"
    EXHAUSTIVE = "exhaustive"


@dataclass
class FrontendConfig:
    pointer_size_bytes: int = 8
    char_signed: bool = True
    enable_preprocessor: bool = True
    predefined_macros: Dict[str, str] = field(
        default_factory=lambda: {
            "__MEMCON_VERIFY__": "1",
            "__STDC__": "1",
            "__STDC_VERSION__": "201112L",
            "NULL": "((void*)0)",
        }
    )
    include_paths: List[str] = field(default_factory=list)
    max_macro_expansion_depth: int = 64
    run_ir_optimizations: bool = True
    inline_threshold_instructions: int = 32
    max_errors: int = 100


@dataclass
class AbstractInterpConfig:
    enabled: bool = True
    enable_interval_domain: bool = True
    enable_octagon_domain: bool = True
    enable_congruence_domain: bool = True
    enable_points_to_domain: bool = True
    enable_ownership_domain: bool = True
    enable_lockset_domain: bool = True
    widening_delay: int = 3
    narrowing_iterations: int = 2
    max_fixpoint_iterations: int = 500
    context_sensitivity_k: int = 2
    field_sensitive: bool = True
    disjunctive_branch_limit: int = 8
    report_potential_leaks: bool = True


@dataclass
class SymbolicConfig:
    enabled: bool = True
    search_strategy: str = "coverage_guided"  # dfs | bfs | random_path | coverage_guided | bug_targeted
    max_paths: int = 256
    max_depth: int = 250
    max_loop_iterations: int = 16
    solver_timeout_ms: int = 2000
    enable_state_merging: bool = False
    enable_dpor: bool = True
    max_context_switches: int = 4
    max_thread_steps: int = 500
    refute_abstract_warnings: bool = True
    default_bitwidth: int = 64


@dataclass
class LockGraphConfig:
    enabled: bool = True
    interprocedural: bool = True
    filter_gate_locks: bool = True
    filter_happens_before: bool = True
    check_max_cycle_length: int = 8
    detect_data_races: bool = True
    detect_atomicity_violations: bool = True
    detect_condvar_misuse: bool = True
    detect_lock_leaks: bool = True
    enforce_lock_hierarchy: bool = True


@dataclass
class DynamicConfig:
    enabled: bool = True
    entry_function: str = "main"
    max_steps: int = 50_000
    max_threads: int = 32
    scheduler_policy: str = "pct"  # round_robin | random | pct | dpor
    pct_num_runs: int = 8
    pct_depth_bound: int = 3
    fuzz_iterations: int = 16
    fuzz_seed: int = 1337
    quarantine_size: int = 64
    redzone_bytes: int = 16
    enable_goodlock: bool = True
    enable_fasttrack: bool = True


@dataclass
class ReportConfig:
    use_color: bool = True
    include_witness_traces: bool = True
    include_counterexamples: bool = True
    include_refuted: bool = False
    max_diagnostics: int = 500
    sarif_path: Optional[str] = None
    json_path: Optional[str] = None
    html_path: Optional[str] = None


@dataclass
class VerifierConfig:
    profile: AnalysisProfile = AnalysisProfile.BALANCED
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    abstract_interp: AbstractInterpConfig = field(default_factory=AbstractInterpConfig)
    symbolic: SymbolicConfig = field(default_factory=SymbolicConfig)
    lock_graph: LockGraphConfig = field(default_factory=LockGraphConfig)
    dynamic: DynamicConfig = field(default_factory=DynamicConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    time_budget_seconds: float = 120.0

    @classmethod
    def from_profile(cls, profile: AnalysisProfile) -> VerifierConfig:
        cfg = cls(profile=profile)
        if profile == AnalysisProfile.FAST:
            cfg.abstract_interp.enable_octagon_domain = False
            cfg.abstract_interp.context_sensitivity_k = 1
            cfg.symbolic.max_paths = 48
            cfg.symbolic.max_loop_iterations = 6
            cfg.symbolic.max_context_switches = 2
            cfg.dynamic.pct_num_runs = 2
            cfg.dynamic.fuzz_iterations = 4
        elif profile == AnalysisProfile.THOROUGH:
            cfg.abstract_interp.context_sensitivity_k = 3
            cfg.abstract_interp.widening_delay = 5
            cfg.symbolic.max_paths = 512
            cfg.symbolic.max_loop_iterations = 24
            cfg.symbolic.max_context_switches = 6
            cfg.dynamic.pct_num_runs = 16
            cfg.dynamic.fuzz_iterations = 32
        elif profile == AnalysisProfile.SOUND:
            cfg.abstract_interp.enable_octagon_domain = True
            cfg.abstract_interp.widening_delay = 4
            cfg.abstract_interp.narrowing_iterations = 3
            cfg.abstract_interp.report_potential_leaks = True
            cfg.symbolic.refute_abstract_warnings = False
            cfg.lock_graph.filter_gate_locks = True
        elif profile == AnalysisProfile.EXHAUSTIVE:
            cfg.abstract_interp.context_sensitivity_k = 4
            cfg.abstract_interp.widening_delay = 6
            cfg.abstract_interp.narrowing_iterations = 4
            cfg.symbolic.max_paths = 1024
            cfg.symbolic.max_loop_iterations = 32
            cfg.symbolic.max_context_switches = 8
            cfg.dynamic.pct_num_runs = 32
            cfg.dynamic.fuzz_iterations = 64
        return cfg
