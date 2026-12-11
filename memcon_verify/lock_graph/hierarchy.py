"""Global lock-rank hierarchy inference and minimal lock-order inversion reporting.

Implements ``LockHierarchyAnalyzer`` over a ``LockGraph``:
1. Builds a weighted lock-order constraint graph from blocking lock edges.
2. Decomposes the graph into strongly connected components using
   ``DirectedGraph.tarjan_scc()``.
3. Solves the Minimum Feedback Arc Set (FAS) problem per cyclic SCC using
   exact bitmask dynamic programming for small SCCs (``|S| <= 12``) and
   the Eades-Lin-Smyth greedy FAS heuristic for larger SCCs.
4. Runs Kahn's ``DirectedGraph.topological_sort()`` on the acyclic remainder
   and computes longest-path lock-rank assignments ``rank(u) < rank(v)``.
5. Reports ``BugCategory.LOCK_ORDER_INVERSION`` diagnostics on minimal
   feedback-arc edges with concrete rank tables and remediation advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.config import LockGraphConfig
from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Diagnostic,
    EngineSource,
    WitnessStep,
)
from ..core.graph import DirectedGraph
from ..core.source import SourceSpan
from .lock_graph import DeadlockCycle, LockGraph
from .lock_model import LockEdgeContext, LockId


@dataclass(frozen=True)
class LockOrderEdgeInfo:
    """Aggregated lock-order edge ``src -> dst`` weighted by acquisition sites."""

    src: LockId
    dst: LockId
    weight: int
    contexts: Tuple[LockEdgeContext, ...]


@dataclass(frozen=True)
class LockInversionFinding:
    """Minimal feedback-arc edge violating the inferred global lock hierarchy."""

    src: LockId
    dst: LockId
    src_rank: int
    dst_rank: int
    edge_weight: int
    dominant_weight: int
    contexts: Tuple[LockEdgeContext, ...]
    dominant_contexts: Tuple[LockEdgeContext, ...]
    is_in_confirmed_deadlock: bool = False


@dataclass
class LockHierarchyResult:
    """Inferred global lock-rank partial order, inversion edges, and diagnostics."""

    ranks: Dict[LockId, int] = field(default_factory=dict)
    ordered_locks: List[LockId] = field(default_factory=list)
    inversion_edges: List[LockInversionFinding] = field(default_factory=list)
    dominant_edges: List[LockOrderEdgeInfo] = field(default_factory=list)
    is_acyclic: bool = True
    diagnostics: List[Diagnostic] = field(default_factory=list)

    def format_rank_table(self) -> str:
        if not self.ordered_locks:
            return "<empty lock hierarchy>"
        parts = [f"rank {self.ranks[l]}: {l.canonical_id}" for l in self.ordered_locks]
        return " < ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_acyclic": self.is_acyclic,
            "ranks": {l.canonical_id: r for l, r in sorted(self.ranks.items(), key=lambda kv: (kv[1], kv[0].canonical_id))},
            "ordered_locks": [l.canonical_id for l in self.ordered_locks],
            "inversions": [
                {
                    "src": inv.src.canonical_id,
                    "dst": inv.dst.canonical_id,
                    "src_rank": inv.src_rank,
                    "dst_rank": inv.dst_rank,
                    "is_in_confirmed_deadlock": inv.is_in_confirmed_deadlock,
                }
                for inv in self.inversion_edges
            ],
        }


class LockHierarchyAnalyzer:
    """Infers a global lock-acquisition rank order and pinpoints minimal inversions."""

    def __init__(self, config: Optional[LockGraphConfig] = None) -> None:
        self.config = config or LockGraphConfig()

    def analyze(
        self,
        lock_graph: LockGraph,
        confirmed_cycles: Optional[List[DeadlockCycle]] = None,
    ) -> LockHierarchyResult:
        if not self.config.enforce_lock_hierarchy:
            return LockHierarchyResult()

        # Collect blocking edges over singleton non-private locks
        edge_map: Dict[Tuple[LockId, LockId], List[LockEdgeContext]] = {}
        all_locks: Set[LockId] = set(l for l in lock_graph.nodes() if l.is_singleton and not l.is_thread_private)
        for u, v, ctx in lock_graph.all_edges():
            if ctx.is_trylock or u == v:
                continue
            if not (u.is_singleton and v.is_singleton):
                continue
            if u.is_thread_private or v.is_thread_private:
                continue
            all_locks.add(u)
            all_locks.add(v)
            edge_map.setdefault((u, v), []).append(ctx)

        if not all_locks:
            return LockHierarchyResult()

        # Build weighted constraint graph
        weighted_graph: DirectedGraph[LockId, LockOrderEdgeInfo] = DirectedGraph()
        for l in sorted(all_locks):
            weighted_graph.add_node(l)
        for (u, v), ctxs in sorted(edge_map.items()):
            info = LockOrderEdgeInfo(src=u, dst=v, weight=len(ctxs), contexts=tuple(ctxs))
            weighted_graph.add_edge(u, v, info)

        # Track edges participating in confirmed deadlocks
        deadlock_pairs: Set[Tuple[LockId, LockId]] = set()
        for cyc in (confirmed_cycles or ()):
            k = len(cyc.locks)
            if k >= 2:
                for i in range(k):
                    deadlock_pairs.add((cyc.locks[i], cyc.locks[(i + 1) % k]))

        # Find minimal feedback arc set per SCC
        sccs = weighted_graph.tarjan_scc()
        fas_pairs: Set[Tuple[LockId, LockId]] = set()
        for comp in sccs:
            if len(comp) < 2:
                continue
            comp_set = set(comp)
            sub_edges: Dict[Tuple[LockId, LockId], int] = {}
            for u in comp:
                for v in weighted_graph.successors(u):
                    if v in comp_set:
                        lbls = weighted_graph.edge_labels(u, v)
                        sub_edges[(u, v)] = lbls[0].weight if lbls else 1
            if len(comp) <= 12:
                order = self._exact_min_fas_order(sorted(comp), sub_edges)
            else:
                order = self._greedy_fas_order(sorted(comp), sub_edges)
            pos = {node: idx for idx, node in enumerate(order)}
            for (u, v) in sub_edges:
                if pos[u] > pos[v]:
                    fas_pairs.add((u, v))

        # Construct DAG without feedback-arc edges and assign longest-path ranks
        dag: DirectedGraph[LockId, LockOrderEdgeInfo] = DirectedGraph()
        for l in sorted(all_locks):
            dag.add_node(l)
        dominant_edges: List[LockOrderEdgeInfo] = []
        for (u, v), ctxs in sorted(edge_map.items()):
            info = LockOrderEdgeInfo(src=u, dst=v, weight=len(ctxs), contexts=tuple(ctxs))
            if (u, v) not in fas_pairs:
                dag.add_edge(u, v, info)
                dominant_edges.append(info)

        topo = dag.topological_sort()
        if topo is None:
            # Defensive fallback (should never trigger after FAS removal)
            topo = sorted(all_locks)

        ranks: Dict[LockId, int] = {}
        for node in topo:
            preds = dag.predecessors(node)
            if not preds:
                ranks[node] = 1
            else:
                ranks[node] = max(ranks[p] + 1 for p in preds)

        ordered_locks = sorted(topo, key=lambda l: (ranks[l], l.canonical_id))

        inversions: List[LockInversionFinding] = []
        diagnostics: List[Diagnostic] = []
        for u, v in sorted(fas_pairs):
            ctxs = tuple(edge_map[(u, v)])
            # Locate dominant path/edge supporting v -> ... -> u
            dom_ctxs: List[LockEdgeContext] = []
            if (v, u) in edge_map:
                dom_ctxs.extend(edge_map[(v, u)])
                dom_w = len(edge_map[(v, u)])
            else:
                path = dag.shortest_path(v, u)
                dom_w = 0
                if path and len(path) >= 2:
                    for i in range(len(path) - 1):
                        p_ctxs = edge_map.get((path[i], path[i + 1]), [])
                        dom_ctxs.extend(p_ctxs)
                        dom_w += len(p_ctxs)
            # If gate-lock filtering is enabled and this edge is NOT in any confirmed
            # deadlock cycle, skip reporting an inversion when all opposing edges share
            # a common exclusive singleton gate lock with every ctx of (u, v).
            if (
                self.config.filter_gate_locks
                and (u, v) not in deadlock_pairs
                and dom_ctxs
                and self._all_pairs_gate_protected(ctxs, dom_ctxs)
            ):
                continue
            finding = LockInversionFinding(
                src=u,
                dst=v,
                src_rank=ranks[u],
                dst_rank=ranks[v],
                edge_weight=len(ctxs),
                dominant_weight=dom_w,
                contexts=ctxs,
                dominant_contexts=tuple(dom_ctxs),
                is_in_confirmed_deadlock=((u, v) in deadlock_pairs),
            )
            inversions.append(finding)
            diagnostics.append(self._inversion_to_diagnostic(finding, ranks, ordered_locks))

        return LockHierarchyResult(
            ranks=ranks,
            ordered_locks=ordered_locks,
            inversion_edges=inversions,
            dominant_edges=dominant_edges,
            is_acyclic=(len(inversions) == 0),
            diagnostics=diagnostics,
        )

    @staticmethod
    def _exact_min_fas_order(
        nodes: List[LockId],
        edges: Dict[Tuple[LockId, LockId], int],
    ) -> List[LockId]:
        """Held-Karp bitmask DP computing the exact minimum-weight Feedback Arc Set order."""
        n = len(nodes)
        idx_of = {node: i for i, node in enumerate(nodes)}
        # w_mat[u_idx][v_idx] = weight of edge u -> v
        w_mat = [[0] * n for _ in range(n)]
        for (u, v), w in edges.items():
            w_mat[idx_of[u]][idx_of[v]] = w

        full_mask = (1 << n) - 1
        inf = 10**15
        dp = [inf] * (1 << n)
        parent = [-1] * (1 << n)
        dp[0] = 0

        for mask in range(1 << n):
            cur_cost = dp[mask]
            if cur_cost >= inf:
                continue
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                # Backward cost when placing `nxt` after all nodes already in `mask`:
                # every edge `nxt -> prev` for `prev in mask` becomes a backward edge.
                back_cost = 0
                for prev in range(n):
                    if mask & (1 << prev):
                        back_cost += w_mat[nxt][prev]
                nmask = mask | (1 << nxt)
                ncost = cur_cost + back_cost
                if ncost < dp[nmask]:
                    dp[nmask] = ncost
                    parent[nmask] = nxt

        order: List[LockId] = []
        cur = full_mask
        while cur > 0:
            last = parent[cur]
            if last < 0:
                break
            order.append(nodes[last])
            cur ^= 1 << last
        order.reverse()
        return order

    @staticmethod
    def _greedy_fas_order(
        nodes: List[LockId],
        edges: Dict[Tuple[LockId, LockId], int],
    ) -> List[LockId]:
        """Eades-Lin-Smyth greedy heuristic for larger cyclic SCCs."""
        rem = set(nodes)
        out_adj: Dict[LockId, Dict[LockId, int]] = {u: {} for u in nodes}
        in_adj: Dict[LockId, Dict[LockId, int]] = {u: {} for u in nodes}
        for (u, v), w in edges.items():
            out_adj[u][v] = w
            in_adj[v][u] = w

        s1: List[LockId] = []
        s2: List[LockId] = []

        def remove_node(u: LockId) -> None:
            rem.remove(u)
            for v in list(out_adj[u]):
                in_adj[v].pop(u, None)
            for p in list(in_adj[u]):
                out_adj[p].pop(u, None)

        while rem:
            changed = True
            while changed and rem:
                changed = False
                for u in sorted(rem):
                    if not out_adj[u]:
                        s2.append(u)
                        remove_node(u)
                        changed = True
                        break
                    if not in_adj[u]:
                        s1.append(u)
                        remove_node(u)
                        changed = True
                        break
            if not rem:
                break
            best_u = max(
                sorted(rem),
                key=lambda u: (
                    sum(out_adj[u].values()) - sum(in_adj[u].values()),
                    -len(in_adj[u]),
                ),
            )
            s1.append(best_u)
            remove_node(best_u)

        s2.reverse()
        return s1 + s2

    @staticmethod
    def _all_pairs_gate_protected(
        ctxs: Sequence[LockEdgeContext],
        dom_ctxs: Sequence[LockEdgeContext],
    ) -> bool:
        for c1 in ctxs:
            g1 = {g for g in c1.gate_locks if g.is_singleton}
            if not g1:
                return False
            for c2 in dom_ctxs:
                g2 = {g for g in c2.gate_locks if g.is_singleton}
                if not (g1 & g2):
                    return False
        return True

    @staticmethod
    def _inversion_to_diagnostic(
        inv: LockInversionFinding,
        ranks: Dict[LockId, int],
        ordered_locks: List[LockId],
    ) -> Diagnostic:
        primary_ctx = inv.contexts[0]
        primary_fn = (
            primary_ctx.acquire_point.function_name
            if primary_ctx.acquire_point is not None
            else primary_ctx.thread_ctx.entry_function
        )
        rank_summary = " < ".join(f"{l.canonical_id}(r={ranks[l]})" for l in ordered_locks)
        sec: List[Tuple[str, SourceSpan]] = []
        for dc in inv.dominant_contexts[:3]:
            if dc.source_span is not None:
                sec.append(
                    (
                        f"dominant hierarchy edge in '{dc.thread_ctx.thread_id}'",
                        dc.source_span,
                    )
                )
        sev = BugSeverity.HIGH if inv.is_in_confirmed_deadlock else BugSeverity.MEDIUM
        conf = Confidence.HIGH if (inv.src.is_singleton and inv.dst.is_singleton) else Confidence.MEDIUM
        witness = [
            WitnessStep(
                1,
                primary_ctx.thread_ctx.thread_id,
                primary_fn,
                f"Holds higher-rank lock {inv.src.canonical_id} (rank {inv.src_rank})",
                span=primary_ctx.held_span,
                lockset=(inv.src.canonical_id,),
            ),
            WitnessStep(
                2,
                primary_ctx.thread_ctx.thread_id,
                primary_fn,
                f"Acquires lower-rank lock {inv.dst.canonical_id} (rank {inv.dst_rank}), inverting {rank_summary}",
                span=primary_ctx.source_span,
                lockset=(inv.src.canonical_id, inv.dst.canonical_id),
            ),
        ]
        return Diagnostic(
            category=BugCategory.LOCK_ORDER_INVERSION,
            severity=sev,
            confidence=conf,
            engine=EngineSource.LOCK_GRAPH,
            message=(
                f"Lock-order inversion: '{inv.src.canonical_id}' (inferred rank {inv.src_rank}) -> "
                f"'{inv.dst.canonical_id}' (inferred rank {inv.dst_rank}) violates inferred lock hierarchy "
                f"[{rank_summary}]."
            ),
            function_name=primary_fn,
            span=primary_ctx.source_span,
            secondary_spans=sec,
            witness=witness,
            remediation=(
                f"Acquire '{inv.dst.canonical_id}' (rank {inv.dst_rank}) before '{inv.src.canonical_id}' "
                f"(rank {inv.src_rank}) to conform to inferred lock hierarchy: {rank_summary}."
            ),
            metadata={
                "src_lock": inv.src.canonical_id,
                "dst_lock": inv.dst.canonical_id,
                "src_rank": inv.src_rank,
                "dst_rank": inv.dst_rank,
                "in_confirmed_deadlock": inv.is_in_confirmed_deadlock,
                "inferred_ranks": {l.canonical_id: r for l, r in ranks.items()},
            },
        )


__all__ = [
    "LockHierarchyAnalyzer",
    "LockHierarchyResult",
    "LockInversionFinding",
    "LockOrderEdgeInfo",
]
