"""Abstract Concurrency Domain: Locksets, Thread-Escape, Happens-Before Lifecycle, and Atomic Publication.

Provides:
- :class:`LockMode` / :class:`LockHoldInfo` / :class:`LocksetDomain`: Must-held and
  may-held locksets with Exclusive/Shared modes, recursion counts, and atomic region depth
- :class:`EscapeState` / :class:`EscapeDomain`: Flow-sensitive thread-escape lattice
- :class:`ThreadLifecycle` / :class:`ThreadLifecycleDomain`: Happens-before thread
  lifecycle (``NotSpawned``, ``Spawned``, ``Joined``, ``Detached``, ``MayBeRunning``)
- :class:`AtomicPubState` / :class:`AtomicPubDomain`: Memory-order publication lattice
- :class:`ConcurrencyDomain`: Combined concurrency abstract domain
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from ..core.source import SourceSpan
from ..core.types import LockKind
from ..frontend.ir import MemoryOrder
from .interval import Interval
from .lattice import AbstractDomain


class LockMode(str, Enum):
    BOTTOM = "bottom"
    SHARED = "shared"
    EXCLUSIVE = "exclusive"
    EITHER = "either"

    def leq(self, other: LockMode) -> bool:
        if self == LockMode.BOTTOM or other == LockMode.EITHER:
            return True
        return self == other

    def join(self, other: LockMode) -> LockMode:
        if self == LockMode.BOTTOM:
            return other
        if other == LockMode.BOTTOM:
            return self
        if self == other:
            return self
        return LockMode.EITHER

    def meet(self, other: LockMode) -> LockMode:
        if self == LockMode.EITHER:
            return other
        if other == LockMode.EITHER:
            return self
        if self == other:
            return self
        return LockMode.BOTTOM


@dataclass(frozen=True, slots=True)
class LockHoldInfo:
    """Lock holding metadata for a single abstract lock object."""

    mode: LockMode
    count: Interval
    lock_kind: LockKind = LockKind.MUTEX
    span: Optional[SourceSpan] = None

    def leq(self, other: LockHoldInfo) -> bool:
        return self.mode.leq(other.mode) and self.count.leq(other.count)

    def join(self, other: LockHoldInfo) -> LockHoldInfo:
        return LockHoldInfo(
            mode=self.mode.join(other.mode),
            count=self.count.join(other.count),
            lock_kind=self.lock_kind,
            span=self.span or other.span,
        )

    def meet(self, other: LockHoldInfo) -> Optional[LockHoldInfo]:
        m = self.mode.meet(other.mode)
        c = self.count.meet(other.count)
        if m == LockMode.BOTTOM or c.is_bottom():
            return None
        return LockHoldInfo(mode=m, count=c, lock_kind=self.lock_kind, span=self.span or other.span)

    def widen(self, other: LockHoldInfo) -> LockHoldInfo:
        return LockHoldInfo(
            mode=self.mode.join(other.mode),
            count=self.count.widen(other.count),
            lock_kind=self.lock_kind,
            span=self.span or other.span,
        )


class LocksetDomain(AbstractDomain["LocksetDomain"]):
    """Dual Must-Held (intersection at join) and May-Held (union at join) Lockset domain."""

    __slots__ = ("_must", "_may", "_atomic_depth", "_is_bot")

    def __init__(
        self,
        must_held: Optional[Mapping[str, LockHoldInfo]] = None,
        may_held: Optional[Mapping[str, LockHoldInfo]] = None,
        atomic_depth: Optional[Interval] = None,
        *,
        is_bottom: bool = False,
    ) -> None:
        if is_bottom:
            self._is_bot = True
            self._must: Dict[str, LockHoldInfo] = {}
            self._may: Dict[str, LockHoldInfo] = {}
            self._atomic_depth = Interval.bottom()
            return
        self._is_bot = False
        self._must = dict(must_held or {})
        self._may = dict(may_held or {})
        # Maintain invariant: every must-held lock is also may-held
        for lid, info in self._must.items():
            if lid in self._may:
                self._may[lid] = self._may[lid].join(info)
            else:
                self._may[lid] = info
        self._atomic_depth = atomic_depth if atomic_depth is not None else Interval.const(0)

    @classmethod
    def bottom(cls) -> LocksetDomain:
        return cls(is_bottom=True)

    @classmethod
    def top(cls) -> LocksetDomain:
        return cls()

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (
            (not self._is_bot)
            and len(self._must) == 0
            and len(self._may) == 0
            and self._atomic_depth == Interval.const(0)
        )

    @property
    def must_held(self) -> Dict[str, LockHoldInfo]:
        return dict(self._must)

    @property
    def may_held(self) -> Dict[str, LockHoldInfo]:
        return dict(self._may)

    @property
    def atomic_depth(self) -> Interval:
        return self._atomic_depth

    def must_hold(self, lock_id: str) -> bool:
        return (not self._is_bot) and (lock_id in self._must)

    def may_hold(self, lock_id: str) -> bool:
        return (not self._is_bot) and (lock_id in self._may)

    def in_atomic_section(self) -> bool:
        return (not self._is_bot) and (self._atomic_depth.lo > 0)

    def acquire(
        self,
        lock_ids: Iterable[str],
        mode: LockMode = LockMode.EXCLUSIVE,
        lock_kind: LockKind = LockKind.MUTEX,
        span: Optional[SourceSpan] = None,
    ) -> LocksetDomain:
        if self._is_bot:
            return self
        ids = list(dict.fromkeys(lock_ids))
        if not ids:
            return self
        nxt_must = dict(self._must)
        nxt_may = dict(self._may)
        is_singleton = len(ids) == 1

        for lid in ids:
            prev_may = nxt_may.get(lid)
            new_count = (
                prev_may.count.add(Interval.const(1))
                if prev_may is not None
                else Interval.const(1)
            )
            info = LockHoldInfo(mode=mode, count=new_count, lock_kind=lock_kind, span=span)
            if prev_may is None:
                nxt_may[lid] = info
            else:
                nxt_may[lid] = LockHoldInfo(
                    mode=prev_may.mode.join(mode),
                    count=new_count,
                    lock_kind=lock_kind,
                    span=span or prev_may.span,
                )
            if is_singleton:
                prev_must = nxt_must.get(lid)
                must_cnt = (
                    prev_must.count.add(Interval.const(1))
                    if prev_must is not None
                    else Interval.const(1)
                )
                nxt_must[lid] = LockHoldInfo(
                    mode=mode if prev_must is None else prev_must.mode.join(mode),
                    count=must_cnt,
                    lock_kind=lock_kind,
                    span=span or (prev_must.span if prev_must else None),
                )
        return LocksetDomain(nxt_must, nxt_may, self._atomic_depth)

    def release(self, lock_ids: Iterable[str]) -> Tuple[LocksetDomain, bool]:
        """Release lock(s); returns ``(new_domain, maybe_unlock_without_lock)``."""
        if self._is_bot:
            return (self, False)
        ids = list(dict.fromkeys(lock_ids))
        if not ids:
            return (self, False)
        nxt_must = dict(self._must)
        nxt_may = dict(self._may)
        is_singleton = len(ids) == 1
        missing_warning = not any(lid in self._may for lid in ids)

        for lid in ids:
            if lid in nxt_must and is_singleton:
                cur = nxt_must[lid]
                dec = cur.count.sub(Interval.const(1))
                if dec.hi <= 0:
                    del nxt_must[lid]
                else:
                    nxt_must[lid] = replace(cur, count=dec.meet(Interval(1, dec.hi)))
            elif lid in nxt_must and not is_singleton:
                # Weak release removes from must_held conservatively
                del nxt_must[lid]

            if lid in nxt_may:
                cur_m = nxt_may[lid]
                dec_m = cur_m.count.sub(Interval.const(1))
                if is_singleton and dec_m.hi <= 0:
                    del nxt_may[lid]
                elif is_singleton:
                    nxt_may[lid] = replace(cur_m, count=dec_m.meet(Interval(0, dec_m.hi)))
                    if cur_m.count.lo <= 1 and dec_m.lo <= 0 and dec_m.hi > 0:
                        # Count may now be 0 or >0; keep in may_held with count >= 1 or drop if 0
                        pass
                else:
                    nxt_may[lid] = replace(cur_m, count=Interval(0, cur_m.count.hi))

        return (LocksetDomain(nxt_must, nxt_may, self._atomic_depth), missing_warning)

    def enter_atomic(self) -> LocksetDomain:
        if self._is_bot:
            return self
        return LocksetDomain(self._must, self._may, self._atomic_depth.add(Interval.const(1)))

    def exit_atomic(self) -> LocksetDomain:
        if self._is_bot:
            return self
        dec = self._atomic_depth.sub(Interval.const(1)).meet(Interval(0, self._atomic_depth.hi))
        if dec.is_bottom():
            dec = Interval.const(0)
        return LocksetDomain(self._must, self._may, dec)

    def leq(self, other: LocksetDomain) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        # Must-held: superset is smaller (more must-locks held => smaller concretization)
        for lid, o_info in other._must.items():
            s_info = self._must.get(lid)
            if s_info is None or not s_info.leq(o_info):
                return False
        # May-held: subset is smaller
        for lid, s_info in self._may.items():
            o_info = other._may.get(lid)
            if o_info is None or not s_info.leq(o_info):
                return False
        return self._atomic_depth.leq(other._atomic_depth)

    def join(self, other: LocksetDomain) -> LocksetDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        must = {
            lid: self._must[lid].join(other._must[lid])
            for lid in (self._must.keys() & other._must.keys())
        }
        may: Dict[str, LockHoldInfo] = {}
        for lid in self._may.keys() | other._may.keys():
            i1, i2 = self._may.get(lid), other._may.get(lid)
            may[lid] = i1.join(i2) if (i1 is not None and i2 is not None) else (i1 or i2)  # type: ignore[assignment]
        return LocksetDomain(must, may, self._atomic_depth.join(other._atomic_depth))

    def meet(self, other: LocksetDomain) -> LocksetDomain:
        if self._is_bot or other._is_bot:
            return LocksetDomain.bottom()
        must: Dict[str, LockHoldInfo] = {}
        for lid in self._must.keys() | other._must.keys():
            i1, i2 = self._must.get(lid), other._must.get(lid)
            if i1 is not None and i2 is not None:
                m = i1.meet(i2)
                if m is None:
                    return LocksetDomain.bottom()
                must[lid] = m
            else:
                must[lid] = i1 if i1 is not None else i2  # type: ignore[assignment]
        may: Dict[str, LockHoldInfo] = {}
        for lid in self._may.keys() & other._may.keys():
            m = self._may[lid].meet(other._may[lid])
            if m is not None:
                may[lid] = m
        ad = self._atomic_depth.meet(other._atomic_depth)
        if ad.is_bottom():
            return LocksetDomain.bottom()
        return LocksetDomain(must, may, ad)

    def widen(self, other: LocksetDomain) -> LocksetDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        must = {
            lid: self._must[lid].widen(other._must[lid])
            for lid in (self._must.keys() & other._must.keys())
        }
        may: Dict[str, LockHoldInfo] = {}
        for lid in self._may.keys() | other._may.keys():
            i1, i2 = self._may.get(lid), other._may.get(lid)
            may[lid] = i1.widen(i2) if (i1 is not None and i2 is not None) else (i1 or i2)  # type: ignore[assignment]
        return LocksetDomain(must, may, self._atomic_depth.widen(other._atomic_depth))

    def narrow(self, other: LocksetDomain) -> LocksetDomain:
        if self._is_bot or other._is_bot:
            return LocksetDomain.bottom()
        return self.meet(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LocksetDomain):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return (
            self._must == other._must
            and self._may == other._may
            and self._atomic_depth == other._atomic_depth
        )

    def __repr__(self) -> str:
        if self._is_bot:
            return "Lockset(Bottom)"
        return f"Lockset(must={sorted(self._must)}, may={sorted(self._may)})"


class EscapeState(str, Enum):
    BOTTOM = "bottom"
    THREAD_LOCAL = "thread_local"
    CONDITIONALLY_ESCAPED = "conditionally_escaped"
    THREAD_ESCAPED = "thread_escaped"

    def rank(self) -> int:
        return {
            EscapeState.BOTTOM: 0,
            EscapeState.THREAD_LOCAL: 1,
            EscapeState.CONDITIONALLY_ESCAPED: 2,
            EscapeState.THREAD_ESCAPED: 3,
        }[self]

    def leq(self, other: EscapeState) -> bool:
        return self.rank() <= other.rank()

    def join(self, other: EscapeState) -> EscapeState:
        return self if self.rank() >= other.rank() else other

    def meet(self, other: EscapeState) -> EscapeState:
        return self if self.rank() <= other.rank() else other


class ThreadLifecycle(str, Enum):
    BOTTOM = "bottom"
    NOT_SPAWNED = "not_spawned"
    SPAWNED = "spawned"
    JOINED = "joined"
    DETACHED = "detached"
    MAY_BE_RUNNING = "may_be_running"

    def leq(self, other: ThreadLifecycle) -> bool:
        if self == ThreadLifecycle.BOTTOM or other == ThreadLifecycle.MAY_BE_RUNNING:
            return True
        if other == ThreadLifecycle.BOTTOM or self == ThreadLifecycle.MAY_BE_RUNNING:
            return False
        return self == other

    def join(self, other: ThreadLifecycle) -> ThreadLifecycle:
        if self == ThreadLifecycle.BOTTOM:
            return other
        if other == ThreadLifecycle.BOTTOM:
            return self
        if self == other:
            return self
        return ThreadLifecycle.MAY_BE_RUNNING

    def meet(self, other: ThreadLifecycle) -> ThreadLifecycle:
        if self == ThreadLifecycle.MAY_BE_RUNNING:
            return other
        if other == ThreadLifecycle.MAY_BE_RUNNING:
            return self
        if self == other:
            return self
        return ThreadLifecycle.BOTTOM

    def may_be_active(self) -> bool:
        return self in (ThreadLifecycle.SPAWNED, ThreadLifecycle.DETACHED, ThreadLifecycle.MAY_BE_RUNNING)


@dataclass(frozen=True, slots=True)
class ThreadInfo:
    thread_id: str
    entry_fn: Optional[str]
    arg_sites: FrozenSet[str]
    lifecycle: ThreadLifecycle
    span: Optional[SourceSpan] = None

    def leq(self, other: ThreadInfo) -> bool:
        return self.lifecycle.leq(other.lifecycle) and self.arg_sites <= other.arg_sites

    def join(self, other: ThreadInfo) -> ThreadInfo:
        return ThreadInfo(
            thread_id=self.thread_id,
            entry_fn=self.entry_fn if self.entry_fn == other.entry_fn else (self.entry_fn or other.entry_fn),
            arg_sites=self.arg_sites | other.arg_sites,
            lifecycle=self.lifecycle.join(other.lifecycle),
            span=self.span or other.span,
        )


class AtomicPubState(str, Enum):
    BOTTOM = "bottom"
    UNPUBLISHED = "unpublished"
    RELAXED = "relaxed"
    RELEASE_ACQUIRE = "release_acquire"
    SEQ_CST = "seq_cst"

    @classmethod
    def from_memory_order(cls, order: MemoryOrder) -> AtomicPubState:
        return {
            MemoryOrder.RELAXED: cls.RELAXED,
            MemoryOrder.CONSUME: cls.RELEASE_ACQUIRE,
            MemoryOrder.ACQUIRE: cls.RELEASE_ACQUIRE,
            MemoryOrder.RELEASE: cls.RELEASE_ACQUIRE,
            MemoryOrder.ACQ_REL: cls.RELEASE_ACQUIRE,
            MemoryOrder.SEQ_CST: cls.SEQ_CST,
        }[order]

    def rank(self) -> int:
        return {
            AtomicPubState.BOTTOM: 0,
            AtomicPubState.UNPUBLISHED: 1,
            AtomicPubState.RELAXED: 2,
            AtomicPubState.RELEASE_ACQUIRE: 3,
            AtomicPubState.SEQ_CST: 4,
        }[self]

    def leq(self, other: AtomicPubState) -> bool:
        return self.rank() <= other.rank()

    def join(self, other: AtomicPubState) -> AtomicPubState:
        # Joining unpublished and published keeps conservative lower happens-before guarantee
        if self == AtomicPubState.BOTTOM:
            return other
        if other == AtomicPubState.BOTTOM:
            return self
        return self if self.rank() <= other.rank() else other

    def meet(self, other: AtomicPubState) -> AtomicPubState:
        return self if self.rank() >= other.rank() else other


class ConcurrencyDomain(AbstractDomain["ConcurrencyDomain"]):
    """Unified abstract domain for locksets, thread escapes, happens-before, and atomics."""

    __slots__ = ("lockset", "escapes", "threads", "atomics", "_is_bot")

    def __init__(
        self,
        lockset: Optional[LocksetDomain] = None,
        escapes: Optional[Mapping[str, EscapeState]] = None,
        threads: Optional[Mapping[str, ThreadInfo]] = None,
        atomics: Optional[Mapping[str, AtomicPubState]] = None,
        *,
        is_bottom: bool = False,
    ) -> None:
        if is_bottom or (lockset is not None and lockset.is_bottom()):
            self._is_bot = True
            self.lockset = LocksetDomain.bottom()
            self.escapes: Dict[str, EscapeState] = {}
            self.threads: Dict[str, ThreadInfo] = {}
            self.atomics: Dict[str, AtomicPubState] = {}
            return
        self._is_bot = False
        self.lockset = lockset if lockset is not None else LocksetDomain.top()
        self.escapes = dict(escapes or {})
        self.threads = dict(threads or {})
        self.atomics = dict(atomics or {})

    @classmethod
    def bottom(cls) -> ConcurrencyDomain:
        return cls(is_bottom=True)

    @classmethod
    def top(cls) -> ConcurrencyDomain:
        return cls()

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (
            not self._is_bot
            and self.lockset.is_top()
            and not self.escapes
            and not self.threads
            and not self.atomics
        )

    def get_escape(self, site_id: str) -> EscapeState:
        if self._is_bot:
            return EscapeState.BOTTOM
        return self.escapes.get(site_id, EscapeState.THREAD_LOCAL)

    def mark_escaped(self, site_ids: Iterable[str], state: EscapeState = EscapeState.THREAD_ESCAPED) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        nxt = dict(self.escapes)
        for sid in site_ids:
            nxt[sid] = nxt.get(sid, EscapeState.THREAD_LOCAL).join(state)
        return ConcurrencyDomain(self.lockset, nxt, self.threads, self.atomics)

    def spawn_thread(
        self,
        thread_id: str,
        entry_fn: Optional[str],
        arg_sites: Iterable[str],
        span: Optional[SourceSpan] = None,
    ) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        args_set = frozenset(arg_sites)
        nxt_threads = dict(self.threads)
        prev = nxt_threads.get(thread_id)
        info = ThreadInfo(
            thread_id=thread_id,
            entry_fn=entry_fn,
            arg_sites=args_set,
            lifecycle=ThreadLifecycle.SPAWNED,
            span=span,
        )
        nxt_threads[thread_id] = info if prev is None else prev.join(info)
        nxt_esc = dict(self.escapes)
        for sid in args_set:
            nxt_esc[sid] = nxt_esc.get(sid, EscapeState.THREAD_LOCAL).join(EscapeState.THREAD_ESCAPED)
        return ConcurrencyDomain(self.lockset, nxt_esc, nxt_threads, self.atomics)

    def join_thread(self, thread_ids: Iterable[str]) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        ids = list(dict.fromkeys(thread_ids))
        nxt_threads = dict(self.threads)
        strong = len(ids) == 1
        for tid in ids:
            cur = nxt_threads.get(tid)
            if cur is not None:
                new_lc = ThreadLifecycle.JOINED if strong else cur.lifecycle.join(ThreadLifecycle.JOINED)
                nxt_threads[tid] = replace(cur, lifecycle=new_lc)
        return ConcurrencyDomain(self.lockset, self.escapes, nxt_threads, self.atomics)

    def detach_thread(self, thread_ids: Iterable[str]) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        ids = list(dict.fromkeys(thread_ids))
        nxt_threads = dict(self.threads)
        strong = len(ids) == 1
        for tid in ids:
            cur = nxt_threads.get(tid)
            if cur is not None:
                new_lc = ThreadLifecycle.DETACHED if strong else cur.lifecycle.join(ThreadLifecycle.DETACHED)
                nxt_threads[tid] = replace(cur, lifecycle=new_lc)
        return ConcurrencyDomain(self.lockset, self.escapes, nxt_threads, self.atomics)

    def publish_atomic(self, key: str, order: MemoryOrder) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        nxt_at = dict(self.atomics)
        st = AtomicPubState.from_memory_order(order)
        nxt_at[key] = st if key not in nxt_at else nxt_at[key].meet(st)
        return ConcurrencyDomain(self.lockset, self.escapes, self.threads, nxt_at)

    def apply_fence(self, order: MemoryOrder) -> ConcurrencyDomain:
        if self._is_bot:
            return self
        st = AtomicPubState.from_memory_order(order)
        nxt_at = {k: v.meet(st) for k, v in self.atomics.items()}
        nxt_at["__fence__"] = st
        return ConcurrencyDomain(self.lockset, self.escapes, self.threads, nxt_at)

    def active_threads(self) -> List[ThreadInfo]:
        return [t for t in self.threads.values() if t.lifecycle.may_be_active()]

    def leq(self, other: ConcurrencyDomain) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        if not self.lockset.leq(other.lockset):
            return False
        for sid, e1 in self.escapes.items():
            if not e1.leq(other.escapes.get(sid, EscapeState.THREAD_LOCAL)):
                return False
        for tid, t1 in self.threads.items():
            t2 = other.threads.get(tid)
            if t2 is None or not t1.leq(t2):
                return False
        for ak, a2 in other.atomics.items():
            a1 = self.atomics.get(ak, AtomicPubState.UNPUBLISHED)
            if not a1.leq(a2):
                return False
        return True

    def join(self, other: ConcurrencyDomain) -> ConcurrencyDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        ls = self.lockset.join(other.lockset)
        esc: Dict[str, EscapeState] = {}
        for sid in self.escapes.keys() | other.escapes.keys():
            esc[sid] = self.escapes.get(sid, EscapeState.THREAD_LOCAL).join(
                other.escapes.get(sid, EscapeState.THREAD_LOCAL)
            )
        th: Dict[str, ThreadInfo] = {}
        for tid in self.threads.keys() | other.threads.keys():
            t1, t2 = self.threads.get(tid), other.threads.get(tid)
            th[tid] = t1.join(t2) if (t1 is not None and t2 is not None) else (t1 or t2)  # type: ignore[assignment]
        at: Dict[str, AtomicPubState] = {}
        for ak in self.atomics.keys() & other.atomics.keys():
            at[ak] = self.atomics[ak].join(other.atomics[ak])
        return ConcurrencyDomain(ls, esc, th, at)

    def meet(self, other: ConcurrencyDomain) -> ConcurrencyDomain:
        if self._is_bot or other._is_bot:
            return ConcurrencyDomain.bottom()
        ls = self.lockset.meet(other.lockset)
        if ls.is_bottom():
            return ConcurrencyDomain.bottom()
        esc: Dict[str, EscapeState] = {}
        for sid in self.escapes.keys() & other.escapes.keys():
            esc[sid] = self.escapes[sid].meet(other.escapes[sid])
        th: Dict[str, ThreadInfo] = {}
        for tid in self.threads.keys() | other.threads.keys():
            t1, t2 = self.threads.get(tid), other.threads.get(tid)
            if t1 is not None and t2 is not None:
                lc = t1.lifecycle.meet(t2.lifecycle)
                if lc == ThreadLifecycle.BOTTOM:
                    return ConcurrencyDomain.bottom()
                th[tid] = replace(t1, lifecycle=lc, arg_sites=t1.arg_sites | t2.arg_sites)
            else:
                th[tid] = t1 or t2  # type: ignore[assignment]
        at: Dict[str, AtomicPubState] = {}
        for ak in self.atomics.keys() | other.atomics.keys():
            a1, a2 = self.atomics.get(ak), other.atomics.get(ak)
            at[ak] = a1.meet(a2) if (a1 is not None and a2 is not None) else (a1 or a2)  # type: ignore[assignment]
        return ConcurrencyDomain(ls, esc, th, at)

    def widen(self, other: ConcurrencyDomain) -> ConcurrencyDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        joined = self.join(other)
        return ConcurrencyDomain(
            self.lockset.widen(other.lockset),
            joined.escapes,
            joined.threads,
            joined.atomics,
        )

    def narrow(self, other: ConcurrencyDomain) -> ConcurrencyDomain:
        if self._is_bot or other._is_bot:
            return ConcurrencyDomain.bottom()
        return self.meet(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConcurrencyDomain):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return (
            self.lockset == other.lockset
            and self.escapes == other.escapes
            and self.threads == other.threads
            and self.atomics == other.atomics
        )

    def __repr__(self) -> str:
        if self._is_bot:
            return "Concurrency(Bottom)"
        return f"Concurrency({self.lockset}, escaped={len(self.escapes)}, threads={len(self.threads)})"
