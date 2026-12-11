"""Flow-sensitive and context-sensitive Abstract Heap Domain.

Combines:
- Nullability lattice (``Bottom < Null, NotNull < MaybeNull``)
- Allocation-site Ownership & Typestate FSM (``Uninitialized``, ``Owned``,
  ``SharedEscaped``, ``Moved``, ``Freed``, ``DoubleFreed``, ``Leaked``, ``StackDangling``)
- Must/May Alias Cardinality (``Zero < One < Many``) distinguishing strong vs weak updates
- Field/offset-sensitive initialization state (``Uninit``, ``Init``, ``MaybeInit``)
- Pointer offsets + relational ``BufferBounds`` checking (underflow/overflow/alloc overflow)
- Reference-reachability tracking for overwrite leaks, early-return leaks, and stack dangling
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from ..core.diagnostics import BugCategory, BugSeverity, Confidence
from ..core.source import SourceSpan
from ..frontend.points_to_prepass import MemoryRegionKind
from .congruence import StridedInterval
from .interval import NEG_INF, POS_INF, Interval, TernaryTruth, is_inf
from .lattice import AbstractDomain
from .octagon import OctagonDomain


class Nullability(str, Enum):
    BOTTOM = "bottom"
    NULL = "null"
    NOT_NULL = "not_null"
    MAYBE_NULL = "maybe_null"

    def is_bottom(self) -> bool:
        return self == Nullability.BOTTOM

    def is_top(self) -> bool:
        return self == Nullability.MAYBE_NULL

    def must_be_null(self) -> bool:
        return self == Nullability.NULL

    def must_not_be_null(self) -> bool:
        return self == Nullability.NOT_NULL

    def may_be_null(self) -> bool:
        return self in (Nullability.NULL, Nullability.MAYBE_NULL)

    def leq(self, other: Nullability) -> bool:
        if self == Nullability.BOTTOM or other == Nullability.MAYBE_NULL:
            return True
        return self == other

    def join(self, other: Nullability) -> Nullability:
        if self == Nullability.BOTTOM:
            return other
        if other == Nullability.BOTTOM:
            return self
        if self == other:
            return self
        return Nullability.MAYBE_NULL

    def meet(self, other: Nullability) -> Nullability:
        if self == Nullability.MAYBE_NULL:
            return other
        if other == Nullability.MAYBE_NULL:
            return self
        if self == other:
            return self
        return Nullability.BOTTOM


class TypestateFlag(str, Enum):
    UNINITIALIZED = "uninitialized"
    OWNED = "owned"
    SHARED_ESCAPED = "shared_escaped"
    MOVED = "moved"
    FREED = "freed"
    DOUBLE_FREED = "double_freed"
    LEAKED = "leaked"
    STACK_DANGLING = "stack_dangling"


class Cardinality(str, Enum):
    ZERO = "zero"
    ONE = "one"
    MANY = "many"

    def is_singleton(self) -> bool:
        return self == Cardinality.ONE

    def leq(self, other: Cardinality) -> bool:
        order = {Cardinality.ZERO: 0, Cardinality.ONE: 1, Cardinality.MANY: 2}
        return order[self] <= order[other]

    def join(self, other: Cardinality) -> Cardinality:
        order = {Cardinality.ZERO: 0, Cardinality.ONE: 1, Cardinality.MANY: 2}
        return self if order[self] >= order[other] else other

    def meet(self, other: Cardinality) -> Cardinality:
        order = {Cardinality.ZERO: 0, Cardinality.ONE: 1, Cardinality.MANY: 2}
        return self if order[self] <= order[other] else other


class InitState(str, Enum):
    BOTTOM = "bottom"
    UNINIT = "uninit"
    INIT = "init"
    MAYBE_INIT = "maybe_init"

    def leq(self, other: InitState) -> bool:
        if self == InitState.BOTTOM or other == InitState.MAYBE_INIT:
            return True
        return self == other

    def join(self, other: InitState) -> InitState:
        if self == InitState.BOTTOM:
            return other
        if other == InitState.BOTTOM:
            return self
        if self == other:
            return self
        return InitState.MAYBE_INIT

    def meet(self, other: InitState) -> InitState:
        if self == InitState.MAYBE_INIT:
            return other
        if other == InitState.MAYBE_INIT:
            return self
        if self == other:
            return self
        return InitState.BOTTOM


@dataclass(frozen=True, slots=True)
class OwnershipState(AbstractDomain["OwnershipState"]):
    """Finite powerset lattice over :class:`TypestateFlag` preserving path-sensitive states."""

    flags: FrozenSet[TypestateFlag]

    @classmethod
    def bottom(cls) -> OwnershipState:
        return cls(frozenset())

    @classmethod
    def top(cls) -> OwnershipState:
        return cls(frozenset(TypestateFlag))

    @classmethod
    def of(cls, *flags: TypestateFlag) -> OwnershipState:
        return cls(frozenset(flags))

    def is_bottom(self) -> bool:
        return len(self.flags) == 0

    def is_top(self) -> bool:
        return len(self.flags) == len(TypestateFlag)

    def leq(self, other: OwnershipState) -> bool:
        return self.flags <= other.flags

    def join(self, other: OwnershipState) -> OwnershipState:
        return OwnershipState(self.flags | other.flags)

    def meet(self, other: OwnershipState) -> OwnershipState:
        return OwnershipState(self.flags & other.flags)

    def widen(self, other: OwnershipState) -> OwnershipState:
        return self.join(other)

    def narrow(self, other: OwnershipState) -> OwnershipState:
        return self.meet(other)

    def may_be_freed(self) -> bool:
        return bool(self.flags & {TypestateFlag.FREED, TypestateFlag.DOUBLE_FREED})

    def must_be_freed(self) -> bool:
        return bool(self.flags) and self.flags <= {TypestateFlag.FREED, TypestateFlag.DOUBLE_FREED}

    def may_be_dangling(self) -> bool:
        return bool(
            self.flags
            & {TypestateFlag.FREED, TypestateFlag.DOUBLE_FREED, TypestateFlag.STACK_DANGLING}
        )

    def must_be_dangling(self) -> bool:
        return bool(self.flags) and self.flags <= {
            TypestateFlag.FREED,
            TypestateFlag.DOUBLE_FREED,
            TypestateFlag.STACK_DANGLING,
        }

    def may_be_owned(self) -> bool:
        return TypestateFlag.OWNED in self.flags

    def must_be_owned(self) -> bool:
        return bool(self.flags) and self.flags <= {TypestateFlag.OWNED, TypestateFlag.UNINITIALIZED}

    def is_escaped_or_moved(self) -> bool:
        return bool(self.flags & {TypestateFlag.SHARED_ESCAPED, TypestateFlag.MOVED})

    def must_be_escaped_or_moved(self) -> bool:
        return bool(self.flags) and self.flags <= {TypestateFlag.SHARED_ESCAPED, TypestateFlag.MOVED}

    def __str__(self) -> str:
        if not self.flags:
            return "Bottom"
        return "{" + ",".join(sorted(f.value for f in self.flags)) + "}"


@dataclass(frozen=True)
class AllocSiteState:
    """Flow-sensitive abstract descriptor for a single memory allocation site."""

    site_id: str
    kind: MemoryRegionKind
    function_name: str
    alloc_size: Interval
    ownership: OwnershipState
    cardinality: Cardinality
    init_state: InitState
    field_inits: Tuple[Tuple[str, InitState], ...] = ()
    size_var: Optional[str] = None
    alloc_span: Optional[SourceSpan] = None
    free_span: Optional[SourceSpan] = None

    def get_field_init(self, field_key: str) -> InitState:
        for k, st in self.field_inits:
            if k == field_key:
                return st
        return self.init_state

    def with_field_init(self, field_key: str, st: InitState, strong: bool) -> AllocSiteState:
        cur_map = dict(self.field_inits)
        if strong:
            cur_map[field_key] = st
        else:
            prev = cur_map.get(field_key, self.init_state)
            cur_map[field_key] = prev.join(st)
        return replace(self, field_inits=tuple(sorted(cur_map.items())))

    def leq(self, other: AllocSiteState) -> bool:
        if self.site_id != other.site_id:
            return False
        return (
            self.alloc_size.leq(other.alloc_size)
            and self.ownership.leq(other.ownership)
            and self.cardinality.leq(other.cardinality)
            and self.init_state.leq(other.init_state)
            and self._fields_leq(other)
        )

    def _fields_leq(self, other: AllocSiteState) -> bool:
        m1 = dict(self.field_inits)
        m2 = dict(other.field_inits)
        for k in m1.keys() | m2.keys():
            s1 = m1.get(k, self.init_state)
            s2 = m2.get(k, other.init_state)
            if not s1.leq(s2):
                return False
        return True

    def join(self, other: AllocSiteState) -> AllocSiteState:
        m1 = dict(self.field_inits)
        m2 = dict(other.field_inits)
        merged_fields: Dict[str, InitState] = {}
        new_init = self.init_state.join(other.init_state)
        for k in m1.keys() | m2.keys():
            v = m1.get(k, self.init_state).join(m2.get(k, other.init_state))
            if v != new_init:
                merged_fields[k] = v
        return AllocSiteState(
            site_id=self.site_id,
            kind=self.kind,
            function_name=self.function_name,
            alloc_size=self.alloc_size.join(other.alloc_size),
            ownership=self.ownership.join(other.ownership),
            cardinality=self.cardinality.join(other.cardinality),
            init_state=new_init,
            field_inits=tuple(sorted(merged_fields.items())),
            size_var=self.size_var if self.size_var == other.size_var else None,
            alloc_span=self.alloc_span or other.alloc_span,
            free_span=self.free_span or other.free_span,
        )

    def widen(self, other: AllocSiteState) -> AllocSiteState:
        joined = self.join(other)
        return replace(joined, alloc_size=self.alloc_size.widen(other.alloc_size))

    def narrow(self, other: AllocSiteState) -> AllocSiteState:
        return replace(
            self,
            alloc_size=self.alloc_size.narrow(other.alloc_size),
            ownership=self.ownership.narrow(other.ownership),
            init_state=self.init_state.meet(other.init_state),
        )


@dataclass(frozen=True, slots=True)
class PtrTarget:
    """Single target allocation site + byte offset interval (+ optional octagon var)."""

    site_id: str
    offset: Interval
    offset_var: Optional[str] = None

    def leq(self, other: PtrTarget) -> bool:
        return self.site_id == other.site_id and self.offset.leq(other.offset)

    def join(self, other: PtrTarget) -> PtrTarget:
        assert self.site_id == other.site_id
        ov = self.offset_var if self.offset_var == other.offset_var else None
        return PtrTarget(self.site_id, self.offset.join(other.offset), ov)

    def widen(self, other: PtrTarget) -> PtrTarget:
        assert self.site_id == other.site_id
        ov = self.offset_var if self.offset_var == other.offset_var else None
        return PtrTarget(self.site_id, self.offset.widen(other.offset), ov)

    def narrow(self, other: PtrTarget) -> PtrTarget:
        assert self.site_id == other.site_id
        ov = self.offset_var if self.offset_var == other.offset_var else None
        return PtrTarget(self.site_id, self.offset.narrow(other.offset), ov)


@dataclass(frozen=True)
class AbstractPtr(AbstractDomain["AbstractPtr"]):
    """Abstract pointer value: target set + nullability + provenance flags."""

    targets: Tuple[PtrTarget, ...]
    nullability: Nullability
    from_alloc_oom: bool = False
    may_be_invalid: bool = False
    _is_bot: bool = False

    def __post_init__(self) -> None:
        if self._is_bot or self.nullability == Nullability.BOTTOM:
            object.__setattr__(self, "_is_bot", True)
            object.__setattr__(self, "nullability", Nullability.BOTTOM)
            object.__setattr__(self, "targets", ())
            return
        if self.nullability == Nullability.NULL:
            object.__setattr__(self, "targets", ())
            object.__setattr__(self, "from_alloc_oom", False)
            return
        # Deduplicate targets by site_id
        by_site: Dict[str, PtrTarget] = {}
        for t in self.targets:
            if not t.offset.is_bottom():
                by_site[t.site_id] = by_site[t.site_id].join(t) if t.site_id in by_site else t
        ordered = tuple(by_site[k] for k in sorted(by_site.keys()))
        object.__setattr__(self, "targets", ordered)
        if not ordered and self.nullability == Nullability.NOT_NULL and not self.may_be_invalid:
            # Non-null pointer to unknown external target remains NOT_NULL with empty explicit targets
            pass

    @classmethod
    def bottom(cls) -> AbstractPtr:
        return cls((), Nullability.BOTTOM, _is_bot=True)

    @classmethod
    def top(cls) -> AbstractPtr:
        return cls((), Nullability.MAYBE_NULL, may_be_invalid=True)

    @classmethod
    def null(cls) -> AbstractPtr:
        return cls((), Nullability.NULL)

    @classmethod
    def to_site(
        cls,
        site_id: str,
        offset: Optional[Interval] = None,
        *,
        nullability: Nullability = Nullability.NOT_NULL,
        from_alloc_oom: bool = False,
        offset_var: Optional[str] = None,
    ) -> AbstractPtr:
        off = offset if offset is not None else Interval.const(0)
        return cls(
            (PtrTarget(site_id, off, offset_var),),
            nullability=nullability,
            from_alloc_oom=from_alloc_oom,
        )

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (
            not self._is_bot
            and self.nullability == Nullability.MAYBE_NULL
            and len(self.targets) == 0
            and self.may_be_invalid
        )

    def site_ids(self) -> FrozenSet[str]:
        return frozenset(t.site_id for t in self.targets)

    def with_offset_delta(self, delta: Interval, new_offset_var: Optional[str] = None) -> AbstractPtr:
        if self._is_bot or self.nullability == Nullability.NULL:
            return self
        new_targets = tuple(
            PtrTarget(t.site_id, t.offset.add(delta), new_offset_var) for t in self.targets
        )
        return AbstractPtr(
            new_targets,
            self.nullability,
            from_alloc_oom=self.from_alloc_oom,
            may_be_invalid=self.may_be_invalid,
        )

    def refine_null(self, is_null: bool) -> AbstractPtr:
        if self._is_bot:
            return self
        if is_null:
            if self.nullability == Nullability.NOT_NULL:
                return AbstractPtr.bottom()
            return AbstractPtr.null()
        if self.nullability == Nullability.NULL:
            return AbstractPtr.bottom()
        return AbstractPtr(
            self.targets,
            Nullability.NOT_NULL,
            from_alloc_oom=False,
            may_be_invalid=self.may_be_invalid,
        )

    def leq(self, other: AbstractPtr) -> bool:
        if self._is_bot or other.is_top():
            return True
        if other._is_bot or self.is_top():
            return False
        if not self.nullability.leq(other.nullability):
            return False
        if self.may_be_invalid and not other.may_be_invalid:
            return False
        other_map = {t.site_id: t for t in other.targets}
        if not other_map and other.may_be_invalid:
            return True
        for t in self.targets:
            ot = other_map.get(t.site_id)
            if ot is None or not t.leq(ot):
                return False
        return True

    def _combine_targets(
        self, other: AbstractPtr, mode: str
    ) -> Tuple[PtrTarget, ...]:
        m1 = {t.site_id: t for t in self.targets}
        m2 = {t.site_id: t for t in other.targets}
        out: List[PtrTarget] = []
        if mode in ("join", "widen"):
            for k in sorted(m1.keys() | m2.keys()):
                if k in m1 and k in m2:
                    out.append(m1[k].join(m2[k]) if mode == "join" else m1[k].widen(m2[k]))
                else:
                    out.append(m1.get(k) or m2[k])
        else:  # meet / narrow
            for k in sorted(m1.keys() & m2.keys()):
                res = m1[k].narrow(m2[k]) if mode == "narrow" else PtrTarget(
                    k, m1[k].offset.meet(m2[k].offset), m1[k].offset_var
                )
                if not res.offset.is_bottom():
                    out.append(res)
        return tuple(out)

    def join(self, other: AbstractPtr) -> AbstractPtr:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        oom = self.from_alloc_oom and other.from_alloc_oom
        if self.nullability == Nullability.NULL or other.nullability == Nullability.NULL:
            oom = False
        return AbstractPtr(
            self._combine_targets(other, "join"),
            self.nullability.join(other.nullability),
            from_alloc_oom=oom,
            may_be_invalid=self.may_be_invalid or other.may_be_invalid,
        )

    def meet(self, other: AbstractPtr) -> AbstractPtr:
        if self._is_bot or other._is_bot:
            return AbstractPtr.bottom()
        null_m = self.nullability.meet(other.nullability)
        if null_m == Nullability.BOTTOM:
            return AbstractPtr.bottom()
        if null_m == Nullability.NULL:
            return AbstractPtr.null()
        tgts = self._combine_targets(other, "meet") if (self.targets and other.targets) else (
            self.targets or other.targets
        )
        return AbstractPtr(
            tgts,
            null_m,
            from_alloc_oom=self.from_alloc_oom and other.from_alloc_oom,
            may_be_invalid=self.may_be_invalid and other.may_be_invalid,
        )

    def widen(self, other: AbstractPtr) -> AbstractPtr:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return AbstractPtr(
            self._combine_targets(other, "widen"),
            self.nullability.join(other.nullability),
            from_alloc_oom=self.from_alloc_oom and other.from_alloc_oom,
            may_be_invalid=self.may_be_invalid or other.may_be_invalid,
        )

    def narrow(self, other: AbstractPtr) -> AbstractPtr:
        if self._is_bot or other._is_bot:
            return AbstractPtr.bottom()
        null_n = self.nullability.meet(other.nullability)
        if null_n == Nullability.BOTTOM:
            return AbstractPtr.bottom()
        return AbstractPtr(
            self._combine_targets(other, "narrow"),
            null_n,
            from_alloc_oom=self.from_alloc_oom and other.from_alloc_oom,
            may_be_invalid=self.may_be_invalid and other.may_be_invalid,
        )

    def __str__(self) -> str:
        if self._is_bot:
            return "Ptr(Bottom)"
        if self.nullability == Nullability.NULL:
            return "Ptr(NULL)"
        tgts = ", ".join(f"{t.site_id}+{t.offset}" for t in self.targets)
        return f"Ptr({self.nullability.value}: [{tgts}])"


@dataclass(frozen=True)
class AbstractMemValue(AbstractDomain["AbstractMemValue"]):
    """Abstract value stored inside a memory cell: numeric StridedInterval + AbstractPtr."""

    numeric: StridedInterval
    pointer: AbstractPtr

    @classmethod
    def bottom(cls) -> AbstractMemValue:
        return cls(StridedInterval.bottom(), AbstractPtr.bottom())

    @classmethod
    def top(cls) -> AbstractMemValue:
        return cls(StridedInterval.top(), AbstractPtr.top())

    def is_bottom(self) -> bool:
        return self.numeric.is_bottom() and self.pointer.is_bottom()

    def is_top(self) -> bool:
        return self.numeric.is_top() and self.pointer.is_top()

    def leq(self, other: AbstractMemValue) -> bool:
        return self.numeric.leq(other.numeric) and self.pointer.leq(other.pointer)

    def join(self, other: AbstractMemValue) -> AbstractMemValue:
        return AbstractMemValue(self.numeric.join(other.numeric), self.pointer.join(other.pointer))

    def meet(self, other: AbstractMemValue) -> AbstractMemValue:
        return AbstractMemValue(self.numeric.meet(other.numeric), self.pointer.meet(other.pointer))

    def widen(self, other: AbstractMemValue) -> AbstractMemValue:
        return AbstractMemValue(self.numeric.widen(other.numeric), self.pointer.widen(other.pointer))

    def narrow(self, other: AbstractMemValue) -> AbstractMemValue:
        return AbstractMemValue(self.numeric.narrow(other.numeric), self.pointer.narrow(other.pointer))


@dataclass(frozen=True)
class HeapHazard:
    """Structured memory safety finding emitted during abstract heap operations."""

    category: BugCategory
    severity: BugSeverity
    confidence: Confidence
    message: str
    site_id: Optional[str] = None
    alloc_span: Optional[SourceSpan] = None
    free_span: Optional[SourceSpan] = None


class HeapDomain(AbstractDomain["HeapDomain"]):
    """Flow-sensitive abstract heap tracking sites, pointers, cells, ownership, and bounds."""

    __slots__ = ("_sites", "_ptrs", "_cells", "_is_bot")

    def __init__(
        self,
        sites: Optional[Mapping[str, AllocSiteState]] = None,
        ptrs: Optional[Mapping[str, AbstractPtr]] = None,
        cells: Optional[Mapping[Tuple[str, str], AbstractMemValue]] = None,
        *,
        is_bottom: bool = False,
    ) -> None:
        if is_bottom:
            self._is_bot = True
            self._sites: Dict[str, AllocSiteState] = {}
            self._ptrs: Dict[str, AbstractPtr] = {}
            self._cells: Dict[Tuple[str, str], AbstractMemValue] = {}
            return
        self._is_bot = False
        self._sites = dict(sites or {})
        self._ptrs = dict(ptrs or {})
        self._cells = dict(cells or {})

    @classmethod
    def bottom(cls) -> HeapDomain:
        return cls(is_bottom=True)

    @classmethod
    def top(cls) -> HeapDomain:
        return cls()

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and not self._sites and not self._ptrs and not self._cells

    @property
    def sites(self) -> Dict[str, AllocSiteState]:
        return dict(self._sites)

    @property
    def ptrs(self) -> Dict[str, AbstractPtr]:
        return dict(self._ptrs)

    @property
    def cells(self) -> Dict[Tuple[str, str], AbstractMemValue]:
        return dict(self._cells)

    def get_site(self, site_id: str) -> Optional[AllocSiteState]:
        return self._sites.get(site_id)

    def get_ptr(self, key: str) -> AbstractPtr:
        if self._is_bot:
            return AbstractPtr.bottom()
        return self._ptrs.get(key, AbstractPtr.top())

    def set_ptr(self, key: str, ptr: AbstractPtr) -> HeapDomain:
        if self._is_bot:
            return self
        if ptr.is_bottom():
            return HeapDomain.bottom()
        nxt = dict(self._ptrs)
        nxt[key] = ptr
        return HeapDomain(self._sites, nxt, self._cells)

    def forget_ptr(self, key: str) -> HeapDomain:
        if self._is_bot or key not in self._ptrs:
            return self
        nxt = dict(self._ptrs)
        del nxt[key]
        return HeapDomain(self._sites, nxt, self._cells)

    # ------------------------------------------------------------------
    # Lattice Operations
    # ------------------------------------------------------------------

    def leq(self, other: HeapDomain) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        for sid, s1 in self._sites.items():
            s2 = other._sites.get(sid)
            if s2 is None or not s1.leq(s2):
                return False
        for pk, p2 in other._ptrs.items():
            p1 = self._ptrs.get(pk, AbstractPtr.top())
            if not p1.leq(p2):
                return False
        for ck, c1 in self._cells.items():
            c2 = other._cells.get(ck)
            if c2 is not None and not c1.leq(c2):
                return False
        return True

    def _combine(self, other: HeapDomain, mode: str) -> HeapDomain:
        if mode in ("join", "widen"):
            sites: Dict[str, AllocSiteState] = {}
            for sid in self._sites.keys() | other._sites.keys():
                s1 = self._sites.get(sid)
                s2 = other._sites.get(sid)
                if s1 is not None and s2 is not None:
                    sites[sid] = s1.join(s2) if mode == "join" else s1.widen(s2)
                else:
                    sites[sid] = s1 if s1 is not None else s2  # type: ignore[assignment]

            ptrs: Dict[str, AbstractPtr] = {}
            for pk in self._ptrs.keys() & other._ptrs.keys():
                p1, p2 = self._ptrs[pk], other._ptrs[pk]
                ptrs[pk] = p1.join(p2) if mode == "join" else p1.widen(p2)

            cells: Dict[Tuple[str, str], AbstractMemValue] = {}
            for ck in self._cells.keys() | other._cells.keys():
                c1 = self._cells.get(ck)
                c2 = other._cells.get(ck)
                if c1 is not None and c2 is not None:
                    cells[ck] = c1.join(c2) if mode == "join" else c1.widen(c2)
                else:
                    cells[ck] = c1 if c1 is not None else c2  # type: ignore[assignment]
            return HeapDomain(sites, ptrs, cells)

        # meet / narrow
        sites = {}
        for sid in self._sites.keys() & other._sites.keys():
            s1, s2 = self._sites[sid], other._sites[sid]
            sites[sid] = s1.narrow(s2) if mode == "narrow" else s1.join(s2)
        if mode == "meet":
            for sid in self._sites.keys() ^ other._sites.keys():
                sites[sid] = self._sites.get(sid) or other._sites[sid]  # type: ignore[assignment]

        ptrs = {}
        for pk in self._ptrs.keys() | other._ptrs.keys():
            p1 = self._ptrs.get(pk, AbstractPtr.top())
            p2 = other._ptrs.get(pk, AbstractPtr.top())
            pv = p1.meet(p2) if mode == "meet" else p1.narrow(p2)
            if pv.is_bottom():
                return HeapDomain.bottom()
            if not pv.is_top():
                ptrs[pk] = pv

        cells = {}
        for ck in self._cells.keys() | other._cells.keys():
            c1 = self._cells.get(ck)
            c2 = other._cells.get(ck)
            if c1 is not None and c2 is not None:
                cv = c1.meet(c2) if mode == "meet" else c1.narrow(c2)
                if not cv.is_top():
                    cells[ck] = cv
            else:
                cv = c1 if c1 is not None else c2
                if cv is not None:
                    cells[ck] = cv
        return HeapDomain(sites, ptrs, cells)

    def join(self, other: HeapDomain) -> HeapDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return self._combine(other, "join")

    def meet(self, other: HeapDomain) -> HeapDomain:
        if self._is_bot or other._is_bot:
            return HeapDomain.bottom()
        return self._combine(other, "meet")

    def widen(self, other: HeapDomain) -> HeapDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return self._combine(other, "widen")

    def narrow(self, other: HeapDomain) -> HeapDomain:
        if self._is_bot or other._is_bot:
            return HeapDomain.bottom()
        return self._combine(other, "narrow")

    # ------------------------------------------------------------------
    # Allocation, Deallocation, Realloc, & Escapes
    # ------------------------------------------------------------------

    def allocate(
        self,
        site_id: str,
        reg_key: str,
        *,
        kind: MemoryRegionKind,
        function_name: str,
        size_bytes: Interval,
        init_state: InitState,
        size_var: Optional[str] = None,
        span: Optional[SourceSpan] = None,
        may_fail_null: bool = False,
    ) -> Tuple[HeapDomain, List[HeapHazard]]:
        """Allocate a stack/heap/global site and bind ``reg_key`` to it."""
        if self._is_bot:
            return (self, [])
        hazards: List[HeapHazard] = []
        existing = self._sites.get(site_id)
        if existing is not None:
            # Re-executing same allocation site in loop -> summary node (Cardinality.MANY)
            # Check if previous unfreed heap allocation is now leaked on overwrite
            if (
                existing.kind == MemoryRegionKind.HEAP_ALLOC
                and existing.ownership.may_be_owned()
                and not self._is_site_reachable_from_memory_or_other_regs(site_id, exclude_reg=reg_key)
            ):
                conf = Confidence.HIGH if existing.ownership.must_be_owned() else Confidence.MEDIUM
                cat = (
                    BugCategory.MEMORY_LEAK
                    if existing.ownership.must_be_owned()
                    else BugCategory.POTENTIAL_MEMORY_LEAK
                )
                hazards.append(
                    HeapHazard(
                        category=cat,
                        severity=BugSeverity.HIGH if conf == Confidence.HIGH else BugSeverity.MEDIUM,
                        confidence=conf,
                        message=f"Heap allocation '{site_id}' leaked across loop/repeated allocation",
                        site_id=site_id,
                        alloc_span=existing.alloc_span,
                    )
                )
            site = AllocSiteState(
                site_id=site_id,
                kind=kind,
                function_name=function_name,
                alloc_size=existing.alloc_size.join(size_bytes),
                ownership=OwnershipState.of(TypestateFlag.OWNED),
                cardinality=Cardinality.MANY,
                init_state=existing.init_state.join(init_state),
                field_inits=existing.field_inits,
                size_var=size_var if existing.size_var == size_var else None,
                alloc_span=span or existing.alloc_span,
            )
        else:
            own = (
                OwnershipState.of(TypestateFlag.OWNED)
                if kind in (MemoryRegionKind.HEAP_ALLOC, MemoryRegionKind.STACK_ALLOCA)
                else OwnershipState.of(TypestateFlag.SHARED_ESCAPED)
            )
            card = Cardinality.MANY if kind == MemoryRegionKind.PARAM_EXTERNAL else Cardinality.ONE
            site = AllocSiteState(
                site_id=site_id,
                kind=kind,
                function_name=function_name,
                alloc_size=size_bytes,
                ownership=own,
                cardinality=card,
                init_state=init_state,
                size_var=size_var,
                alloc_span=span,
            )

        nxt_sites = dict(self._sites)
        nxt_sites[site_id] = site
        nullability = Nullability.MAYBE_NULL if may_fail_null else Nullability.NOT_NULL
        ptr = AbstractPtr.to_site(
            site_id,
            Interval.const(0),
            nullability=nullability,
            from_alloc_oom=may_fail_null,
        )
        nxt_ptrs = dict(self._ptrs)
        nxt_ptrs[reg_key] = ptr
        return (HeapDomain(nxt_sites, nxt_ptrs, self._cells), hazards)

    def free_ptr(
        self,
        ptr: AbstractPtr,
        span: Optional[SourceSpan] = None,
        *,
        is_realloc: bool = False,
    ) -> Tuple[HeapDomain, List[HeapHazard]]:
        """Execute ``free(ptr)`` (or realloc's deallocation of old buffer)."""
        if self._is_bot:
            return (self, [])
        hazards: List[HeapHazard] = []
        if ptr.nullability == Nullability.NULL:
            # In C, free(NULL) is a legal no-op
            return (self, [])

        if not ptr.targets and ptr.may_be_invalid:
            hazards.append(
                HeapHazard(
                    category=BugCategory.INVALID_FREE,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.MEDIUM,
                    message="free() called on potentially invalid or unowned pointer",
                )
            )
            return (self, hazards)

        nxt_sites = dict(self._sites)
        strong_all = len(ptr.targets) == 1
        for tgt in ptr.targets:
            site = nxt_sites.get(tgt.site_id)
            if site is None:
                continue

            # 1. Check non-heap free (stack or global or function)
            if site.kind in (MemoryRegionKind.STACK_ALLOCA, MemoryRegionKind.GLOBAL_VAR, MemoryRegionKind.FUNCTION_OBJ):
                hazards.append(
                    HeapHazard(
                        category=BugCategory.INVALID_FREE,
                        severity=BugSeverity.CRITICAL,
                        confidence=Confidence.HIGH if strong_all else Confidence.MEDIUM,
                        message=f"Invalid free of {site.kind.value} memory '{site.site_id}'",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                    )
                )
                continue

            # 2. Check non-zero pointer offset free (freeing interior pointer!)
            if not tgt.offset.contains(0):
                hazards.append(
                    HeapHazard(
                        category=BugCategory.INVALID_FREE,
                        severity=BugSeverity.HIGH,
                        confidence=Confidence.HIGH if strong_all else Confidence.MEDIUM,
                        message=f"Invalid free of interior pointer '{site.site_id}' at offset {tgt.offset}",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                    )
                )
                continue

            # 3. Check double free
            if site.ownership.may_be_freed():
                conf = Confidence.HIGH if (strong_all and site.ownership.must_be_freed()) else Confidence.MEDIUM
                hazards.append(
                    HeapHazard(
                        category=BugCategory.DOUBLE_FREE,
                        severity=BugSeverity.CRITICAL,
                        confidence=conf,
                        message=(
                            f"Double free of allocation '{site.site_id}'"
                            if not is_realloc
                            else f"realloc() on already-freed allocation '{site.site_id}'"
                        ),
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                        free_span=site.free_span,
                    )
                )
                new_own = OwnershipState.of(TypestateFlag.DOUBLE_FREED)
                nxt_sites[tgt.site_id] = replace(
                    site,
                    ownership=new_own if (strong_all and site.cardinality.is_singleton()) else site.ownership.join(new_own),
                    free_span=span or site.free_span,
                )
                continue

            # 4. Normal free: strong update if ONE target and singleton cardinality, else weak
            freed_own = OwnershipState.of(TypestateFlag.FREED)
            if strong_all and site.cardinality.is_singleton() and not ptr.nullability.may_be_null():
                updated_own = freed_own
            else:
                updated_own = site.ownership.join(freed_own)
            nxt_sites[tgt.site_id] = replace(
                site,
                ownership=updated_own,
                free_span=span or site.free_span,
            )

        return (HeapDomain(nxt_sites, self._ptrs, self._cells), hazards)

    # ------------------------------------------------------------------
    # Memory Read / Write / Bounds / Ownership Transfer
    # ------------------------------------------------------------------

    def check_access(
        self,
        ptr: AbstractPtr,
        access_bytes: int,
        *,
        is_write: bool,
        field_key: Optional[str] = None,
        octagon: Optional[OctagonDomain] = None,
    ) -> Tuple[HeapDomain, List[HeapHazard]]:
        """Check nullability, UAF, underflow/overflow bounds, and uninitialized read."""
        if self._is_bot:
            return (self, [])
        hazards: List[HeapHazard] = []

        if ptr.nullability == Nullability.NULL:
            hazards.append(
                HeapHazard(
                    category=BugCategory.NULL_DEREFERENCE,
                    severity=BugSeverity.CRITICAL,
                    confidence=Confidence.HIGH,
                    message="Definite NULL pointer dereference",
                )
            )
            return (HeapDomain.bottom(), hazards)

        if ptr.nullability == Nullability.MAYBE_NULL and not ptr.from_alloc_oom:
            hazards.append(
                HeapHazard(
                    category=BugCategory.NULL_DEREFERENCE,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.MEDIUM,
                    message="Potential NULL pointer dereference",
                )
            )

        strong_all = len(ptr.targets) == 1
        for tgt in ptr.targets:
            site = self._sites.get(tgt.site_id)
            if site is None:
                continue

            # Check UAF / StackDangling
            if site.ownership.may_be_dangling():
                cat = (
                    BugCategory.DANGLING_STACK_RETURN
                    if TypestateFlag.STACK_DANGLING in site.ownership.flags
                    else BugCategory.USE_AFTER_FREE
                )
                conf = Confidence.HIGH if (strong_all and site.ownership.must_be_dangling()) else Confidence.MEDIUM
                hazards.append(
                    HeapHazard(
                        category=cat,
                        severity=BugSeverity.CRITICAL,
                        confidence=conf,
                        message=f"Use-after-free / dangling access to '{site.site_id}'",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                        free_span=site.free_span,
                    )
                )

            # Check bounds: offset + access_bytes in [0, alloc_size]
            off = tgt.offset
            if octagon is not None and tgt.offset_var is not None:
                off = off.meet(octagon.extract_interval(tgt.offset_var))

            if not off.is_bottom():
                if off.hi < 0:
                    hazards.append(
                        HeapHazard(
                            category=BugCategory.BUFFER_UNDERFLOW,
                            severity=BugSeverity.CRITICAL,
                            confidence=Confidence.HIGH if strong_all else Confidence.MEDIUM,
                            message=f"Definite buffer underflow on '{site.site_id}' at offset {off}",
                            site_id=site.site_id,
                            alloc_span=site.alloc_span,
                        )
                    )
                elif off.lo < 0:
                    hazards.append(
                        HeapHazard(
                            category=BugCategory.BUFFER_UNDERFLOW,
                            severity=BugSeverity.HIGH,
                            confidence=Confidence.MEDIUM,
                            message=f"Potential buffer underflow on '{site.site_id}' at offset {off}",
                            site_id=site.site_id,
                            alloc_span=site.alloc_span,
                        )
                    )

                sz = site.alloc_size
                if not is_inf(sz.hi) and access_bytes > 0:
                    end_iv = off.add(Interval.const(access_bytes))
                    # Relational octagon proof check when size_var and offset_var exist
                    rel_proven_safe = False
                    if octagon is not None and tgt.offset_var and site.size_var:
                        diff_iv = octagon.extract_diff_interval(tgt.offset_var, site.size_var)
                        if not is_inf(diff_iv.hi) and diff_iv.hi + access_bytes <= 0:
                            rel_proven_safe = True
                    if not rel_proven_safe:
                        if end_iv.lo > sz.hi:
                            hazards.append(
                                HeapHazard(
                                    category=BugCategory.BUFFER_OVERFLOW,
                                    severity=BugSeverity.CRITICAL,
                                    confidence=Confidence.HIGH if strong_all else Confidence.MEDIUM,
                                    message=(
                                        f"Definite buffer overflow on '{site.site_id}': "
                                        f"access [{end_iv.lo - access_bytes}, {end_iv.hi}] > size {sz}"
                                    ),
                                    site_id=site.site_id,
                                    alloc_span=site.alloc_span,
                                )
                            )
                        elif end_iv.hi > sz.hi:
                            hazards.append(
                                HeapHazard(
                                    category=BugCategory.BUFFER_OVERFLOW,
                                    severity=BugSeverity.HIGH,
                                    confidence=Confidence.MEDIUM,
                                    message=(
                                        f"Potential buffer overflow on '{site.site_id}': "
                                        f"access end {end_iv} may exceed size {sz}"
                                    ),
                                    site_id=site.site_id,
                                    alloc_span=site.alloc_span,
                                )
                            )

            # Check uninitialized read (only on heap/stack where initialization is tracked)
            if not is_write and site.kind in (MemoryRegionKind.HEAP_ALLOC, MemoryRegionKind.STACK_ALLOCA):
                fkey = field_key or self._cell_key_for_offset(tgt.offset)
                ist = site.get_field_init(fkey)
                if ist == InitState.UNINIT and not site.field_inits:
                    hazards.append(
                        HeapHazard(
                            category=BugCategory.UNINITIALIZED_READ,
                            severity=BugSeverity.MEDIUM,
                            confidence=Confidence.HIGH if (strong_all and site.cardinality.is_singleton()) else Confidence.MEDIUM,
                            message=f"Read from uninitialized memory '{site.site_id}'",
                            site_id=site.site_id,
                            alloc_span=site.alloc_span,
                        )
                    )

        return (self, hazards)

    @staticmethod
    def _cell_key_for_offset(offset: Interval, field_name: Optional[str] = None) -> str:
        if field_name:
            return f"f:{field_name}"
        sv = offset.singleton_value()
        if sv is not None:
            return f"@{sv}"
        return "*"

    def store_cell(
        self,
        ptr: AbstractPtr,
        val: AbstractMemValue,
        *,
        field_name: Optional[str] = None,
        current_fn: Optional[str] = None,
    ) -> Tuple[HeapDomain, List[HeapHazard]]:
        """Store ``val`` into memory pointed to by ``ptr``; checks pointer-overwrite leaks."""
        if self._is_bot:
            return (self, [])
        hazards: List[HeapHazard] = []
        nxt_sites = dict(self._sites)
        nxt_cells = dict(self._cells)

        can_strong = (
            len(ptr.targets) == 1
            and ptr.nullability != Nullability.MAYBE_NULL
        )
        overwritten_sites: Set[str] = set()

        for tgt in ptr.targets:
            site = nxt_sites.get(tgt.site_id)
            if site is None:
                continue
            strong = (
                can_strong
                and site.cardinality.is_singleton()
                and (field_name is not None or tgt.offset.is_singleton())
            )
            fkey = self._cell_key_for_offset(tgt.offset, field_name)
            nxt_sites[tgt.site_id] = site.with_field_init(fkey, InitState.INIT, strong=strong)
            if fkey == "*":
                nxt_sites[tgt.site_id] = replace(nxt_sites[tgt.site_id], init_state=InitState.INIT if strong else site.init_state.join(InitState.INIT))

            ck = (tgt.site_id, fkey)
            if strong and ck in nxt_cells:
                overwritten_sites.update(nxt_cells[ck].pointer.site_ids())
            if strong or ck not in nxt_cells:
                nxt_cells[ck] = val
            else:
                nxt_cells[ck] = nxt_cells[ck].join(val)

            # If storing a pointer into a global or escaped/external site, mark stored target sites SharedEscaped
            if site.kind in (MemoryRegionKind.GLOBAL_VAR, MemoryRegionKind.PARAM_EXTERNAL) or site.ownership.is_escaped_or_moved():
                for child_sid in val.pointer.site_ids():
                    self._mark_site_escaped_in_map(nxt_sites, nxt_cells, child_sid, TypestateFlag.SHARED_ESCAPED)

        new_heap = HeapDomain(nxt_sites, self._ptrs, nxt_cells)

        # Check if strong overwrite killed the last reference to any owned heap allocation
        new_site_ids = val.pointer.site_ids()
        for old_sid in overwritten_sites - new_site_ids:
            old_site = new_heap._sites.get(old_sid)
            if (
                old_site is not None
                and old_site.kind == MemoryRegionKind.HEAP_ALLOC
                and old_site.ownership.may_be_owned()
                and (current_fn is None or old_site.function_name == current_fn)
                and not new_heap._is_site_reachable_from_memory_or_other_regs(old_sid)
            ):
                must_leak = old_site.ownership.must_be_owned()
                hazards.append(
                    HeapHazard(
                        category=BugCategory.MEMORY_LEAK if must_leak else BugCategory.POTENTIAL_MEMORY_LEAK,
                        severity=BugSeverity.HIGH if must_leak else BugSeverity.MEDIUM,
                        confidence=Confidence.HIGH if must_leak else Confidence.MEDIUM,
                        message=f"Pointer overwrite leaks last reference to heap allocation '{old_sid}'",
                        site_id=old_sid,
                        alloc_span=old_site.alloc_span,
                    )
                )
                nxt_sites2 = dict(new_heap._sites)
                nxt_sites2[old_sid] = replace(old_site, ownership=OwnershipState.of(TypestateFlag.LEAKED))
                new_heap = HeapDomain(nxt_sites2, new_heap._ptrs, new_heap._cells)

        return (new_heap, hazards)

    def load_cell(
        self,
        ptr: AbstractPtr,
        *,
        field_name: Optional[str] = None,
    ) -> AbstractMemValue:
        if self._is_bot:
            return AbstractMemValue.bottom()
        if not ptr.targets:
            return AbstractMemValue.top()
        acc: Optional[AbstractMemValue] = None
        for tgt in ptr.targets:
            fkey = self._cell_key_for_offset(tgt.offset, field_name)
            cell = self._cells.get((tgt.site_id, fkey))
            if cell is None and fkey != "*":
                cell = self._cells.get((tgt.site_id, "*"))
            if cell is None:
                # Fresh external/global/untracked memory yields top (not bottom)
                site = self._sites.get(tgt.site_id)
                if site is not None and site.kind in (MemoryRegionKind.HEAP_ALLOC, MemoryRegionKind.STACK_ALLOCA) and site.init_state == InitState.INIT:
                    # calloc / zero-initialized
                    cell = AbstractMemValue(StridedInterval.const(0), AbstractPtr.null())
                else:
                    cell = AbstractMemValue.top()
            acc = cell if acc is None else acc.join(cell)
        return acc if acc is not None else AbstractMemValue.top()

    def mark_initialized(self, ptr: AbstractPtr) -> HeapDomain:
        """Mark all target sites of ``ptr`` as initialized (e.g. after memset/memcpy)."""
        if self._is_bot or not ptr.targets:
            return self
        nxt_sites = dict(self._sites)
        strong_all = len(ptr.targets) == 1
        for tgt in ptr.targets:
            site = nxt_sites.get(tgt.site_id)
            if site is not None:
                new_init = InitState.INIT if (strong_all and site.cardinality.is_singleton()) else site.init_state.join(InitState.INIT)
                nxt_sites[tgt.site_id] = replace(site, init_state=new_init)
        return HeapDomain(nxt_sites, self._ptrs, self._cells)

    def mark_escaped(self, ptr: AbstractPtr, flag: TypestateFlag = TypestateFlag.SHARED_ESCAPED) -> HeapDomain:
        """Mark target allocation sites and transitively referenced allocations as escaped/moved."""
        if self._is_bot or not ptr.targets:
            return self
        nxt_sites = dict(self._sites)
        for tgt in ptr.targets:
            self._mark_site_escaped_in_map(nxt_sites, self._cells, tgt.site_id, flag)
        return HeapDomain(nxt_sites, self._ptrs, self._cells)

    @staticmethod
    def _mark_site_escaped_in_map(
        sites: Dict[str, AllocSiteState],
        cells: Mapping[Tuple[str, str], AbstractMemValue],
        root_sid: str,
        flag: TypestateFlag,
    ) -> None:
        work = [root_sid]
        seen: Set[str] = set()
        while work:
            sid = work.pop()
            if sid in seen:
                continue
            seen.add(sid)
            site = sites.get(sid)
            if site is not None and not site.ownership.may_be_freed():
                sites[sid] = replace(site, ownership=OwnershipState.of(flag))
            for (c_sid, _), c_val in cells.items():
                if c_sid == sid:
                    for child in c_val.pointer.site_ids():
                        if child not in seen:
                            work.append(child)

    def _is_site_reachable_from_memory_or_other_regs(
        self, target_sid: str, exclude_reg: Optional[str] = None
    ) -> bool:
        roots: List[str] = []
        for reg_k, ptr in self._ptrs.items():
            if reg_k == exclude_reg:
                continue
            roots.extend(ptr.site_ids())
        for (c_sid, _), c_val in self._cells.items():
            c_site = self._sites.get(c_sid)
            if c_site is not None and c_site.ownership.may_be_dangling():
                continue
            if target_sid in c_val.pointer.site_ids():
                return True
        return target_sid in roots

    def check_function_exit(
        self,
        function_name: str,
        return_ptr: Optional[AbstractPtr],
        out_param_sites: Iterable[str] = (),
        *,
        report_potential_leaks: bool = True,
    ) -> Tuple[HeapDomain, List[HeapHazard]]:
        """Check for memory leaks and dangling stack pointer returns at ``RET``."""
        if self._is_bot:
            return (self, [])
        hazards: List[HeapHazard] = []
        nxt_sites = dict(self._sites)

        # 1. Reachable from return value, globals, out-params, and shared-escaped objects
        escaped_roots: Set[str] = set(out_param_sites)
        if return_ptr is not None:
            escaped_roots.update(return_ptr.site_ids())
        for sid, site in self._sites.items():
            if site.kind == MemoryRegionKind.GLOBAL_VAR or site.ownership.is_escaped_or_moved():
                escaped_roots.add(sid)

        reachable: Set[str] = set()
        work = list(escaped_roots)
        while work:
            sid = work.pop()
            if sid in reachable:
                continue
            reachable.add(sid)
            for (c_sid, _), c_val in self._cells.items():
                if c_sid == sid:
                    for child in c_val.pointer.site_ids():
                        if child not in reachable:
                            work.append(child)

        # 2. Check dangling stack return (return value or escaped global/out-param points to local alloca)
        for sid in reachable:
            site = self._sites.get(sid)
            if (
                site is not None
                and site.kind == MemoryRegionKind.STACK_ALLOCA
                and site.function_name == function_name
            ):
                hazards.append(
                    HeapHazard(
                        category=BugCategory.DANGLING_STACK_RETURN,
                        severity=BugSeverity.CRITICAL,
                        confidence=Confidence.HIGH,
                        message=f"Returning or escaping pointer to stack allocation '{site.site_id}'",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                    )
                )
                nxt_sites[sid] = replace(site, ownership=OwnershipState.of(TypestateFlag.STACK_DANGLING))

        # 3. Check unfreed heap allocations created by this function
        for sid, site in self._sites.items():
            if site.kind != MemoryRegionKind.HEAP_ALLOC or site.function_name != function_name:
                continue
            if sid in reachable:
                # Returned/escaped cleanly -> mark Moved so caller tracks it
                if not site.ownership.may_be_freed() and return_ptr is not None and sid in return_ptr.site_ids():
                    nxt_sites[sid] = replace(site, ownership=OwnershipState.of(TypestateFlag.MOVED))
                continue
            if site.ownership.must_be_owned():
                hazards.append(
                    HeapHazard(
                        category=BugCategory.MEMORY_LEAK,
                        severity=BugSeverity.HIGH,
                        confidence=Confidence.HIGH,
                        message=f"Memory leak of '{site.site_id}' allocated in '{function_name}'",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                    )
                )
                nxt_sites[sid] = replace(site, ownership=OwnershipState.of(TypestateFlag.LEAKED))
            elif report_potential_leaks and site.ownership.may_be_owned():
                hazards.append(
                    HeapHazard(
                        category=BugCategory.POTENTIAL_MEMORY_LEAK,
                        severity=BugSeverity.MEDIUM,
                        confidence=Confidence.MEDIUM,
                        message=f"Potential memory leak of '{site.site_id}' on return path in '{function_name}'",
                        site_id=site.site_id,
                        alloc_span=site.alloc_span,
                    )
                )
                nxt_sites[sid] = replace(site, ownership=OwnershipState.of(TypestateFlag.LEAKED))

        return (HeapDomain(nxt_sites, self._ptrs, self._cells), hazards)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapDomain):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return self._sites == other._sites and self._ptrs == other._ptrs and self._cells == other._cells

    def __repr__(self) -> str:
        if self._is_bot:
            return "Heap(Bottom)"
        return f"Heap(sites={len(self._sites)}, ptrs={len(self._ptrs)}, cells={len(self._cells)})"
