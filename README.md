# MemConVerify — Static & Dynamic Memory & Concurrency Verification Suite

A self-contained, zero-external-API verification platform for detecting **memory leaks, memory safety defects, and concurrency bugs** in systems C/SysC code. Built entirely on the Python 3.12 standard library.

## Core Architecture

1. **Custom IR & Compiler Frontend (`memcon_verify/frontend/`)**
   - Preprocessor with virtual POSIX/C11 headers (`<stdlib.h>`, `<pthread.h>`, `<stdatomic.h>`, `<stdint.h>`, `<stdbool.h>`, `<verifier.h>`), macros (`#`, `##`, variadics), and `#if` constant expression evaluator
   - Exact source-span Lexer, recursive-descent + Pratt Parser with live typedef disambiguation, and Semantic/Type Checker
   - Typed SSA Intermediate Representation (`IRModule`, `IRFunction`, `BasicBlock`, `IRInstruction`) with Cytron Iterated Dominance Frontier Mem2Reg promotion, SCCP, GVN/CSE, DCE, LoopInfo, IR Verifier, and round-trip IR Text Parser
   - Whole-program field-sensitive Andersen Points-To & Thread-Escape prepass

2. **Abstract Interpretation Engine (`memcon_verify/abstract_interp/`)**
   - Non-relational & relational numerical domains: unbounded `Interval`, `Congruence` + `StridedInterval`, Miné `OctagonDomain` (`±x ± y <= c` DBM with integer strong closure), `BitmaskDomain` (`0`/`1`/`?`), and `SignDomain`
   - Flow- & context-sensitive `HeapDomain` (Nullability, Ownership & Typestate FSM, Must/May alias cardinality for strong/weak updates, spatial bounds) and `ConcurrencyDomain` (Must/May Lockset, Thread-Escape, Happens-Before, Atomics)
   - Bourdoncle WTO chaotic fixpoint iterator with threshold widening, narrowing, trace partitioning, and `k`-CFA interprocedural summaries

3. **Custom SMT Solver & Symbolic Execution Engine (`memcon_verify/symbolic/`)**
   - Built 100% from scratch (no Z3 or external solvers):
     - **CDCL SAT Solver** with Tseitin encoding, two-watched-literals BCP, VSIDS + phase saving, 1-UIP conflict analysis, LBD clause database management, Luby restarts, and incremental assumptions/UNSAT cores
     - **Dual Simplex LIA Solver** over exact `Fraction`s with Gomory / branch-and-bound integer cutting planes
     - **Proof-producing Congruence Closure & McCarthy Array Solver**
     - **Combined DPLL(T) `SMTSolver`** with multi-bit bitvector bit-blasting
   - Segmented copy-on-write `SymbolicMemory` with reachability-based heap leak detection, `SymbolicExecutor` (DFS, BFS, RandomPath, CoverageGuided, BugTargeted, warning refutation, witness/counterexample synthesis), and `ConcurrentSymbolicExplorer` with Source-DPOR & Sleep Sets

4. **Lock-Graph & Static Concurrency Analyzer (`memcon_verify/lock_graph/`)**
   - Context- & flow-sensitive `InterproceduralLockAnalyzer` computing lock-effect summaries across helper functions
   - `LockGraphBuilder` + `DeadlockAnalyzer` (Tarjan SCC + Johnson elementary cycles) with **outer gate-lock filtering** and **spawn/join happens-before filtering**
   - Detects `DEADLOCK_CYCLE` (ABBA, N-cycles, multi-instance thread pools), `SELF_DEADLOCK`, `RWLOCK_UPGRADE_DEADLOCK`, `LOCK_LEAK`, `UNLOCK_WITHOUT_LOCK`, `LOCK_DESTROY_WHILE_HELD`, `BLOCKING_WITH_LOCK_HELD`, `LOCK_ORDER_INVERSION` (exact/greedy Minimum Feedback Arc Set), `DATA_RACE`, `ATOMICITY_VIOLATION`, `ORDER_VIOLATION`, and `CONDVAR_MISUSE`

5. **Dynamic IR VM & Online Checkers (`memcon_verify/dynamic/`)**
   - Multi-threaded `IRVirtualMachine` executing compiled SSA IR directly with `RoundRobinScheduler`, `RandomYieldScheduler`, and `PCTScheduler`
   - `ShadowHeap` with redzones, byte-level uninitialized shadow tracking, FIFO UAF quarantine, and Valgrind-style root-set mark-sweep leak classifier (`Definitely Lost`, `Indirectly Lost`, `Possibly Lost`, `Still Reachable`)
   - `TraceChecker` implementing FastTrack epoch/vector-clock race detection and Goodlock potential-deadlock detection
   - `CoverageConcurrencyFuzzer` mutating nondet inputs and concurrency schedules

6. **Unified Pipeline, Reports & CLI (`memcon_verify/pipeline/`, `memcon_verify/reports/`, `memcon_verify/cli/`)**
   - Cross-engine diagnostic fusion & hybrid confidence elevation
   - ANSI terminal reporter, JSON, OASIS SARIF 2.1.0, and self-contained offline interactive HTML5 dashboard with SVG Lock-Order Graph visualizer

## CLI Usage

```bash
python -m memcon_verify verify benchmarks/lru_cache_deadlock.sc --html report.html --sarif out.sarif
python -m memcon_verify analyze benchmarks/slab_allocator_buggy.sc
python -m memcon_verify symexec benchmarks/packet_router_overflow.sc --strategy coverage_guided
python -m memcon_verify lockgraph benchmarks/dining_philosophers_3cycle.sc --dot
python -m memcon_verify run-dynamic benchmarks/ring_buffer_race.sc --scheduler pct --runs 8
python -m memcon_verify dump-ir benchmarks/slab_allocator_clean.sc
python -m memcon_verify benchmark
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
