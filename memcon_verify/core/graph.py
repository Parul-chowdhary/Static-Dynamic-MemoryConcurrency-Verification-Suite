"""Reusable graph data structures and static analysis graph algorithms.

Includes:
- DirectedGraph with labeled edges
- Tarjan strongly connected components (SCC)
- Johnson elementary cycle enumeration (for LockGraph deadlock discovery)
- Cooper-Harvey-Kennedy DominatorTree & Iterated Dominance Frontier (for SSA)
- Bourdoncle Weak Topological Ordering (WTO) (for Abstract Interpretation fixpoint)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    Generic,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
)

N = TypeVar("N")
E = TypeVar("E")


class DirectedGraph(Generic[N, E]):
    """Generic directed multigraph supporting edge attributes and classic algorithms."""

    def __init__(self) -> None:
        self._nodes: Set[N] = set()
        self._node_order: List[N] = []
        self._succ: Dict[N, Dict[N, List[E]]] = {}
        self._pred: Dict[N, Dict[N, List[E]]] = {}

    def add_node(self, node: N) -> None:
        if node not in self._nodes:
            self._nodes.add(node)
            self._node_order.append(node)
            self._succ[node] = {}
            self._pred[node] = {}

    def add_edge(self, src: N, dst: N, label: Optional[E] = None) -> None:
        self.add_node(src)
        self.add_node(dst)
        self._succ[src].setdefault(dst, []).append(label)  # type: ignore[arg-type]
        self._pred[dst].setdefault(src, []).append(label)  # type: ignore[arg-type]

    def has_node(self, node: N) -> bool:
        return node in self._nodes

    def has_edge(self, src: N, dst: N) -> bool:
        return src in self._succ and dst in self._succ[src]

    def nodes(self) -> List[N]:
        return list(self._node_order)

    def successors(self, node: N) -> List[N]:
        return list(self._succ.get(node, {}).keys())

    def predecessors(self, node: N) -> List[N]:
        return list(self._pred.get(node, {}).keys())

    def edge_labels(self, src: N, dst: N) -> List[E]:
        return list(self._succ.get(src, {}).get(dst, []))

    def edges(self) -> List[Tuple[N, N, E]]:
        result: List[Tuple[N, N, E]] = []
        for u in self._node_order:
            for v, labels in self._succ[u].items():
                for lbl in labels:
                    result.append((u, v, lbl))
        return result

    def node_count(self) -> int:
        return len(self._nodes)

    def edge_count(self) -> int:
        return sum(len(lbls) for m in self._succ.values() for lbls in m.values())

    def reachable_from(self, start: N) -> Set[N]:
        if start not in self._nodes:
            return set()
        visited: Set[N] = {start}
        q: deque[N] = deque([start])
        while q:
            u = q.popleft()
            for v in self._succ[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        return visited

    def shortest_path(self, start: N, target: N) -> Optional[List[N]]:
        if start not in self._nodes or target not in self._nodes:
            return None
        if start == target:
            return [start]
        parent: Dict[N, Optional[N]] = {start: None}
        q: deque[N] = deque([start])
        while q:
            u = q.popleft()
            for v in self._succ[u]:
                if v not in parent:
                    parent[v] = u
                    if v == target:
                        path: List[N] = [target]
                        cur: Optional[N] = u
                        while cur is not None:
                            path.append(cur)
                            cur = parent[cur]
                        path.reverse()
                        return path
                    q.append(v)
        return None

    def topological_sort(self) -> Optional[List[N]]:
        """Kahn's topological sort; returns None if a cycle exists."""
        indeg: Dict[N, int] = {n: len(self._pred[n]) for n in self._node_order}
        q: deque[N] = deque(n for n in self._node_order if indeg[n] == 0)
        order: List[N] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in self._succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(self._node_order):
            return None
        return order

    def reverse_postorder(self, entry: N) -> List[N]:
        """Compute reverse postorder (RPO) reachable from entry."""
        if entry not in self._nodes:
            return []
        visited: Set[N] = set()
        post: List[N] = []
        # Iterative DFS to avoid Python recursion limit on deep CFGs
        stack: List[Tuple[N, int, List[N]]] = [(entry, 0, self.successors(entry))]
        visited.add(entry)
        while stack:
            node, idx, succs = stack[-1]
            if idx < len(succs):
                nxt = succs[idx]
                stack[-1] = (node, idx + 1, succs)
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, 0, self.successors(nxt)))
            else:
                stack.pop()
                post.append(node)
        post.reverse()
        return post

    def tarjan_scc(self) -> List[List[N]]:
        """Iterative Tarjan SCC returning components in reverse topological order."""
        index_counter = 0
        indices: Dict[N, int] = {}
        lowlink: Dict[N, int] = {}
        on_stack: Set[N] = set()
        tarjan_stack: List[N] = []
        sccs: List[List[N]] = []

        for root in self._node_order:
            if root in indices:
                continue
            call_stack: List[Tuple[N, int, List[N]]] = [
                (root, 0, self.successors(root))
            ]
            indices[root] = lowlink[root] = index_counter
            index_counter += 1
            tarjan_stack.append(root)
            on_stack.add(root)

            while call_stack:
                v, idx, succs = call_stack[-1]
                if idx < len(succs):
                    w = succs[idx]
                    call_stack[-1] = (v, idx + 1, succs)
                    if w not in indices:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, 0, self.successors(w)))
                    elif w in on_stack:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent]:
                            lowlink[parent] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        comp: List[N] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == v:
                                break
                        sccs.append(comp)
        return sccs

    def elementary_cycles(
        self,
        max_cycle_length: int = 8,
        max_cycles: int = 256,
    ) -> List[List[N]]:
        """Johnson's algorithm for enumerating simple cycles up to bounded length."""
        cycles: List[List[N]] = []
        sccs = self.tarjan_scc()
        # Self-loops first
        for u in self._node_order:
            if self.has_edge(u, u):
                cycles.append([u])
                if len(cycles) >= max_cycles:
                    return cycles

        for comp in sccs:
            if len(comp) < 2:
                continue
            comp_set = set(comp)
            ordered = sorted(comp, key=lambda x: str(x))
            for start_idx, start_node in enumerate(ordered):
                allowed = set(ordered[start_idx:]) & comp_set
                blocked: Set[N] = set()
                b_map: Dict[N, Set[N]] = {n: set() for n in allowed}
                path: List[N] = []

                def unblock(u: N) -> None:
                    stack = [u]
                    while stack:
                        curr = stack.pop()
                        if curr in blocked:
                            blocked.remove(curr)
                            for w in b_map.get(curr, ()):
                                if w in blocked:
                                    stack.append(w)
                            b_map[curr] = set()

                def circuit(v: N) -> bool:
                    if len(cycles) >= max_cycles:
                        return True
                    found = False
                    path.append(v)
                    blocked.add(v)
                    for w in self._succ[v]:
                        if w not in allowed:
                            continue
                        if w == start_node:
                            if len(path) >= 2:
                                cycles.append(list(path))
                                found = True
                                if len(cycles) >= max_cycles:
                                    break
                        elif w not in blocked and len(path) < max_cycle_length:
                            if circuit(w):
                                found = True
                    if found:
                        unblock(v)
                    else:
                        for w in self._succ[v]:
                            if w in allowed:
                                b_map.setdefault(w, set()).add(v)
                    path.pop()
                    return found

                circuit(start_node)
                if len(cycles) >= max_cycles:
                    return cycles
        return cycles


class DominatorTree(Generic[N]):
    """Cooper-Harvey-Kennedy iterative dominator tree and dominance frontier builder."""

    def __init__(self, graph: DirectedGraph[N, object], entry: N) -> None:
        self.entry = entry
        self.rpo = graph.reverse_postorder(entry)
        self.rpo_num: Dict[N, int] = {node: idx for idx, node in enumerate(self.rpo)}
        self.idom: Dict[N, Optional[N]] = {entry: entry}
        self.children: Dict[N, List[N]] = {n: [] for n in self.rpo}
        self.frontiers: Dict[N, Set[N]] = {n: set() for n in self.rpo}
        self._compute_idom(graph)
        self._build_children()
        self._compute_frontiers(graph)

    def _intersect(self, b1: N, b2: N) -> N:
        f1 = b1
        f2 = b2
        while f1 != f2:
            while self.rpo_num[f1] > self.rpo_num[f2]:
                parent = self.idom[f1]
                assert parent is not None
                f1 = parent
            while self.rpo_num[f2] > self.rpo_num[f1]:
                parent = self.idom[f2]
                assert parent is not None
                f2 = parent
        return f1

    def _compute_idom(self, graph: DirectedGraph[N, object]) -> None:
        changed = True
        while changed:
            changed = False
            for node in self.rpo:
                if node == self.entry:
                    continue
                preds = [p for p in graph.predecessors(node) if p in self.idom]
                if not preds:
                    continue
                new_idom = preds[0]
                for p in preds[1:]:
                    if p in self.idom:
                        new_idom = self._intersect(p, new_idom)
                if self.idom.get(node) != new_idom:
                    self.idom[node] = new_idom
                    changed = True

    def _build_children(self) -> None:
        for node in self.rpo:
            if node == self.entry:
                continue
            parent = self.idom.get(node)
            if parent is not None and parent != node:
                self.children[parent].append(node)

    def _compute_frontiers(self, graph: DirectedGraph[N, object]) -> None:
        for b in self.rpo:
            preds = [p for p in graph.predecessors(b) if p in self.rpo_num]
            if len(preds) >= 2:
                b_idom = self.idom.get(b)
                for p in preds:
                    runner: Optional[N] = p
                    while runner is not None and runner != b_idom:
                        self.frontiers[runner].add(b)
                        nxt = self.idom.get(runner)
                        if nxt == runner:
                            break
                        runner = nxt

    def dominates(self, a: N, b: N) -> bool:
        """Return True iff node a dominates node b."""
        if a not in self.rpo_num or b not in self.rpo_num:
            return False
        cur: Optional[N] = b
        while cur is not None:
            if cur == a:
                return True
            if cur == self.entry:
                return False
            nxt = self.idom.get(cur)
            if nxt == cur:
                break
            cur = nxt
        return False

    def iterated_dominance_frontier(self, def_nodes: Iterable[N]) -> Set[N]:
        """Compute IDF(S) using worklist propagation over dominance frontiers."""
        idf: Set[N] = set()
        work: deque[N] = deque()
        visited: Set[N] = set()
        for n in def_nodes:
            if n in self.rpo_num and n not in visited:
                visited.add(n)
                work.append(n)
        while work:
            x = work.popleft()
            for y in self.frontiers.get(x, ()):
                if y not in idf:
                    idf.add(y)
                    if y not in visited:
                        visited.add(y)
                        work.append(y)
        return idf


@dataclass(frozen=True)
class WTOVertex(Generic[N]):
    node: N

    def __str__(self) -> str:
        return str(self.node)


@dataclass(frozen=True)
class WTOComponent(Generic[N]):
    head: N
    body: Tuple[Union[WTOVertex[N], WTOComponent[N]], ...]

    def all_nodes(self) -> List[N]:
        result: List[N] = [self.head]
        for elem in self.body:
            if isinstance(elem, WTOVertex):
                result.append(elem.node)
            else:
                result.extend(elem.all_nodes())
        return result

    def __str__(self) -> str:
        inner = " ".join(str(e) for e in self.body)
        return f"({self.head} {inner})" if inner else f"({self.head})"


WTOElement = Union[WTOVertex[N], WTOComponent[N]]


class WeakTopologicalOrdering(Generic[N]):
    """Bourdoncle's Weak Topological Ordering (WTO) for chaotic fixpoint iteration."""

    def __init__(self, graph: DirectedGraph[N, object], entry: N) -> None:
        self.entry = entry
        self.elements: Tuple[WTOElement[N], ...] = self._build_wto(graph, entry)

    def _build_wto(self, graph: DirectedGraph[N, object], entry: N) -> Tuple[WTOElement[N], ...]:
        if not graph.has_node(entry):
            return ()
        dfn: Dict[N, int] = {}
        num = 0
        stack: List[N] = []

        def visit(vertex: N, partition: List[WTOElement[N]], restricted: Optional[Set[N]]) -> int:
            nonlocal num
            stack.append(vertex)
            num += 1
            dfn[vertex] = num
            head = num
            loop = False
            for succ in graph.successors(vertex):
                if restricted is not None and succ not in restricted:
                    continue
                if dfn.get(succ, 0) == 0:
                    min_val = visit(succ, partition, restricted)
                else:
                    min_val = dfn[succ]
                if min_val <= head:
                    head = min_val
                    loop = True

            if head == dfn[vertex]:
                dfn[vertex] = 10**9
                element = stack.pop()
                if loop:
                    comp_nodes: Set[N] = set()
                    while element != vertex:
                        dfn[element] = 0
                        comp_nodes.add(element)
                        element = stack.pop()
                    comp_nodes.add(vertex)
                    partition.insert(0, self._component(graph, vertex, comp_nodes, visit, dfn))
                else:
                    partition.insert(0, WTOVertex(vertex))
            return head

        top_partition: List[WTOElement[N]] = []
        visit(entry, top_partition, None)
        return tuple(top_partition)

    def _component(
        self,
        graph: DirectedGraph[N, object],
        vertex: N,
        comp_nodes: Set[N],
        visit_fn: Callable[[N, List[WTOElement[N]], Optional[Set[N]]], int],
        dfn: Dict[N, int],
    ) -> WTOComponent[N]:
        sub_partition: List[WTOElement[N]] = []
        for succ in graph.successors(vertex):
            if succ in comp_nodes and succ != vertex and dfn.get(succ, 0) == 0:
                visit_fn(succ, sub_partition, comp_nodes)
        return WTOComponent(head=vertex, body=tuple(sub_partition))

    def heads(self) -> Set[N]:
        res: Set[N] = set()

        def collect(elems: Tuple[WTOElement[N], ...]) -> None:
            for e in elems:
                if isinstance(e, WTOComponent):
                    res.add(e.head)
                    collect(e.body)

        collect(self.elements)
        return res

    def flat_order(self) -> List[N]:
        res: List[N] = []

        def walk(elems: Tuple[WTOElement[N], ...]) -> None:
            for e in elems:
                if isinstance(e, WTOVertex):
                    res.append(e.node)
                else:
                    res.append(e.head)
                    walk(e.body)

        walk(self.elements)
        return res
