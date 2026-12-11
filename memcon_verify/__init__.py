"""Static & Dynamic Memory and Concurrency Verification Suite.

Pure Python standard-library verification platform for systems code featuring:
- Custom preprocessor, C/SysC parser, semantic analyzer, and SSA IR compiler frontend
- Abstract interpretation engine (Interval, Congruence, Octagon/DBM, Points-To, Ownership, Lockset)
- Custom CDCL SAT & SMT solver (Bitvector, LIA, Array, UF) + Symbolic execution with DPOR
- Lock-graph analyzer (Tarjan SCC, Johnson cycles, gate-lock filtering, data-race & atomicity checks)
- Dynamic multi-threaded IR VM with ShadowHeap leak detection, FastTrack race checking, and PCT fuzzing
"""

__version__ = "1.0.0"
__author__ = "MemConVerify Engineering"
