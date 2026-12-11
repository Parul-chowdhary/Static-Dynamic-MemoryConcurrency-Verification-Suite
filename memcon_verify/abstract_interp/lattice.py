"""Core abstract domain lattice interfaces, environments, products, and trace partitioning.

Provides the algebraic foundations for sound abstract interpretation:
- :class:`AbstractDomain`: Complete lattice + widening/narrowing operator contract
- :class:`FlatDomain`: Three-level constant lattice (Bottom < c < Top)
- :class:`MaySetDomain` / :class:`MustSetDomain`: Powerset lattices for may/must facts
- :class:`FunctionalEnv`: Immutable copy-on-write pointwise environment domain
- :class:`ReducedProductDomain`: Generic reduced product with fixpoint reduction
- :class:`TracePartitionDomain`: Bounded disjunctive trace partitioning by path predicates
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Generic,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V", bound="AbstractDomain[Any]")
S = TypeVar("S", bound="AbstractDomain[Any]")
Self = TypeVar("Self", bound="AbstractDomain[Any]")


class AbstractDomain(ABC, Generic[Self]):
    """Abstract base class for complete lattices equipped with widening and narrowing.

    All domain values are treated as immutable value objects. Every lattice
    operation returns a new (or structurally shared immutable) instance and
    never mutates ``self`` or ``other`` in place.
    """

    @abstractmethod
    def is_bottom(self) -> bool:
        """Return True iff this element denotes the empty concretization."""

    @abstractmethod
    def is_top(self) -> bool:
        """Return True iff this element denotes the unconstrained universe."""

    @abstractmethod
    def leq(self, other: Self) -> bool:
        """Return True iff ``self`` is less than or equal to ``other`` (gamma(self) <= gamma(other))."""

    @abstractmethod
    def join(self, other: Self) -> Self:
        """Least upper bound (sound union over-approximation)."""

    @abstractmethod
    def meet(self, other: Self) -> Self:
        """Greatest lower bound (sound intersection over-approximation)."""

    @abstractmethod
    def widen(self, other: Self) -> Self:
        """Widening operator ensuring finite ascending chains."""

    @abstractmethod
    def narrow(self, other: Self) -> Self:
        """Narrowing operator recovering precision during descending iteration."""

    def equiv(self, other: Self) -> bool:
        """Return True iff ``self`` and ``other`` denote the same lattice element."""
        return self.leq(other) and other.leq(self)

    def short_str(self) -> str:
        """Compact single-line representation suitable for diagnostics and witnesses."""
        return str(self)

    @staticmethod
    def join_many(seed_bottom: Self, elements: Iterable[Self]) -> Self:
        """Fold ``join`` across an iterable starting from ``seed_bottom``."""
        acc = seed_bottom
        for elem in elements:
            if acc.is_top():
                return acc
            if not elem.is_bottom():
                acc = acc if acc is elem else (elem if acc.is_bottom() else acc.join(elem))
        return acc

    @staticmethod
    def meet_many(seed_top: Self, elements: Iterable[Self]) -> Self:
        """Fold ``meet`` across an iterable starting from ``seed_top``."""
        acc = seed_top
        for elem in elements:
            if acc.is_bottom():
                return acc
            if not elem.is_top():
                acc = acc if acc is elem else (elem if acc.is_top() else acc.meet(elem))
        return acc


class FlatDomain(AbstractDomain["FlatDomain[T]"], Generic[T]):
    """Three-level flat lattice: Bottom < Const(v) < Top."""

    __slots__ = ("_kind", "_value")

    _BOT = 0
    _VAL = 1
    _TOP = 2

    def __init__(self, kind: int, value: Optional[T] = None) -> None:
        self._kind = kind
        self._value = value

    @classmethod
    def bottom(cls) -> FlatDomain[T]:
        return cls(cls._BOT, None)

    @classmethod
    def top(cls) -> FlatDomain[T]:
        return cls(cls._TOP, None)

    @classmethod
    def const(cls, value: T) -> FlatDomain[T]:
        return cls(cls._VAL, value)

    @property
    def value(self) -> Optional[T]:
        return self._value if self._kind == self._VAL else None

    def is_bottom(self) -> bool:
        return self._kind == self._BOT

    def is_top(self) -> bool:
        return self._kind == self._TOP

    def is_const(self) -> bool:
        return self._kind == self._VAL

    def leq(self, other: FlatDomain[T]) -> bool:
        if self._kind == self._BOT or other._kind == self._TOP:
            return True
        if other._kind == self._BOT or self._kind == self._TOP:
            return False
        return self._value == other._value

    def join(self, other: FlatDomain[T]) -> FlatDomain[T]:
        if self._kind == self._BOT:
            return other
        if other._kind == self._BOT:
            return self
        if self._kind == self._TOP or other._kind == self._TOP:
            return FlatDomain.top()
        if self._value == other._value:
            return self
        return FlatDomain.top()

    def meet(self, other: FlatDomain[T]) -> FlatDomain[T]:
        if self._kind == self._TOP:
            return other
        if other._kind == self._TOP:
            return self
        if self._kind == self._BOT or other._kind == self._BOT:
            return FlatDomain.bottom()
        if self._value == other._value:
            return self
        return FlatDomain.bottom()

    def widen(self, other: FlatDomain[T]) -> FlatDomain[T]:
        # Height is 2, so join is already Noetherian
        return self.join(other)

    def narrow(self, other: FlatDomain[T]) -> FlatDomain[T]:
        return self.meet(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlatDomain):
            return False
        return self._kind == other._kind and self._value == other._value

    def __hash__(self) -> int:
        return hash((self._kind, self._value))

    def __repr__(self) -> str:
        if self._kind == self._BOT:
            return "Flat(Bottom)"
        if self._kind == self._TOP:
            return "Flat(Top)"
        return f"Flat({self._value!r})"


class MaySetDomain(AbstractDomain["MaySetDomain[T]"], Generic[T]):
    """Subset-ordered powerset lattice for may-analysis (join=union, meet=intersection).

    An optional ``is_top`` flag represents an open universe when the full domain
    of elements cannot be enumerated statically.
    """

    __slots__ = ("_items", "_is_top")

    def __init__(self, items: Iterable[T] = (), is_top: bool = False) -> None:
        self._is_top = is_top
        self._items: FrozenSet[T] = frozenset() if is_top else frozenset(items)

    @classmethod
    def bottom(cls) -> MaySetDomain[T]:
        return cls((), is_top=False)

    @classmethod
    def top(cls) -> MaySetDomain[T]:
        return cls((), is_top=True)

    @classmethod
    def singleton(cls, item: T) -> MaySetDomain[T]:
        return cls((item,), is_top=False)

    @property
    def items(self) -> FrozenSet[T]:
        return self._items

    def is_bottom(self) -> bool:
        return not self._is_top and len(self._items) == 0

    def is_top(self) -> bool:
        return self._is_top

    def contains(self, item: T) -> bool:
        return self._is_top or item in self._items

    def add(self, item: T) -> MaySetDomain[T]:
        if self._is_top or item in self._items:
            return self
        return MaySetDomain(self._items | {item}, is_top=False)

    def remove(self, item: T) -> MaySetDomain[T]:
        if self._is_top:
            return self
        if item not in self._items:
            return self
        return MaySetDomain(self._items - {item}, is_top=False)

    def leq(self, other: MaySetDomain[T]) -> bool:
        if other._is_top:
            return True
        if self._is_top:
            return False
        return self._items <= other._items

    def join(self, other: MaySetDomain[T]) -> MaySetDomain[T]:
        if self._is_top or other._is_top:
            return MaySetDomain.top()
        if not self._items:
            return other
        if not other._items:
            return self
        return MaySetDomain(self._items | other._items, is_top=False)

    def meet(self, other: MaySetDomain[T]) -> MaySetDomain[T]:
        if self._is_top:
            return other
        if other._is_top:
            return self
        return MaySetDomain(self._items & other._items, is_top=False)

    def widen(self, other: MaySetDomain[T]) -> MaySetDomain[T]:
        return self.join(other)

    def narrow(self, other: MaySetDomain[T]) -> MaySetDomain[T]:
        return self.meet(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaySetDomain):
            return False
        return self._is_top == other._is_top and self._items == other._items

    def __hash__(self) -> int:
        return hash((self._is_top, self._items))

    def __repr__(self) -> str:
        if self._is_top:
            return "MaySet(Top)"
        if not self._items:
            return "MaySet(Bottom)"
        elems = ", ".join(sorted(str(x) for x in self._items))
        return f"MaySet({{{elems}}})"


class MustSetDomain(AbstractDomain["MustSetDomain[T]"], Generic[T]):
    """Superset-ordered lattice for must-analysis (join=intersection, meet=union).

    ``Top`` is the empty set (no must-facts guaranteed), while ``Bottom`` is a
    dedicated unreachable sentinel ``_is_bottom=True``.
    """

    __slots__ = ("_items", "_is_bottom")

    def __init__(self, items: Iterable[T] = (), is_bottom: bool = False) -> None:
        self._is_bottom = is_bottom
        self._items: FrozenSet[T] = frozenset() if is_bottom else frozenset(items)

    @classmethod
    def bottom(cls) -> MustSetDomain[T]:
        return cls((), is_bottom=True)

    @classmethod
    def top(cls) -> MustSetDomain[T]:
        return cls((), is_bottom=False)

    @classmethod
    def of(cls, items: Iterable[T]) -> MustSetDomain[T]:
        return cls(items, is_bottom=False)

    @property
    def items(self) -> FrozenSet[T]:
        return self._items

    def is_bottom(self) -> bool:
        return self._is_bottom

    def is_top(self) -> bool:
        return not self._is_bottom and len(self._items) == 0

    def contains(self, item: T) -> bool:
        return self._is_bottom or item in self._items

    def add(self, item: T) -> MustSetDomain[T]:
        if self._is_bottom or item in self._items:
            return self
        return MustSetDomain(self._items | {item}, is_bottom=False)

    def remove(self, item: T) -> MustSetDomain[T]:
        if self._is_bottom or item not in self._items:
            return self
        return MustSetDomain(self._items - {item}, is_bottom=False)

    def leq(self, other: MustSetDomain[T]) -> bool:
        if self._is_bottom:
            return True
        if other._is_bottom:
            return False
        # More must-facts means smaller concretization -> superset is smaller in lattice
        return self._items >= other._items

    def join(self, other: MustSetDomain[T]) -> MustSetDomain[T]:
        if self._is_bottom:
            return other
        if other._is_bottom:
            return self
        return MustSetDomain(self._items & other._items, is_bottom=False)

    def meet(self, other: MustSetDomain[T]) -> MustSetDomain[T]:
        if self._is_bottom or other._is_bottom:
            return MustSetDomain.bottom()
        return MustSetDomain(self._items | other._items, is_bottom=False)

    def widen(self, other: MustSetDomain[T]) -> MustSetDomain[T]:
        # Intersection only shrinks toward finite empty set, so join terminates
        return self.join(other)

    def narrow(self, other: MustSetDomain[T]) -> MustSetDomain[T]:
        return self.meet(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MustSetDomain):
            return False
        return self._is_bottom == other._is_bottom and self._items == other._items

    def __hash__(self) -> int:
        return hash((self._is_bottom, self._items))

    def __repr__(self) -> str:
        if self._is_bottom:
            return "MustSet(Bottom)"
        if not self._items:
            return "MustSet(Top/{})"
        elems = ", ".join(sorted(str(x) for x in self._items))
        return f"MustSet({{{elems}}})"


class FunctionalEnv(AbstractDomain["FunctionalEnv[K, V]"], Generic[K, V]):
    """Immutable copy-on-write pointwise environment ``K -> V``.

    Supports sparse default representation with either ``default_value = Top``
    (standard variable environment where unbound variables are unconstrained)
    or a custom ``default_value`` (e.g., ``Bottom`` for sparse heap maps), plus
    strict smash-product behavior when ``smash_bottom=True`` (any bound
    variable becoming Bottom collapses the entire environment to Bottom).
    """

    __slots__ = ("_bindings", "_default", "_is_bot", "_smash_bottom")

    def __init__(
        self,
        bindings: Optional[Mapping[K, V]] = None,
        *,
        default_value: V,
        is_bottom: bool = False,
        smash_bottom: bool = True,
    ) -> None:
        self._default = default_value
        self._smash_bottom = smash_bottom
        if is_bottom:
            self._is_bot = True
            self._bindings: Dict[K, V] = {}
            return

        cleaned: Dict[K, V] = {}
        if bindings:
            for k, v in bindings.items():
                if smash_bottom and v.is_bottom():
                    self._is_bot = True
                    self._bindings = {}
                    return
                if v != default_value:
                    cleaned[k] = v
        self._is_bot = False
        self._bindings = cleaned

    @classmethod
    def top_env(cls, default_top: V, smash_bottom: bool = True) -> FunctionalEnv[K, V]:
        return cls(default_value=default_top, is_bottom=False, smash_bottom=smash_bottom)

    @classmethod
    def bottom_env(cls, default_value: V, smash_bottom: bool = True) -> FunctionalEnv[K, V]:
        return cls(default_value=default_value, is_bottom=True, smash_bottom=smash_bottom)

    @property
    def default_value(self) -> V:
        return self._default

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and self._default.is_top() and len(self._bindings) == 0

    def get(self, key: K) -> V:
        if self._is_bot:
            # Return bottom element matching value domain
            return self._default.meet(self._default) if self._default.is_bottom() else _make_bottom_like(self._default)
        return self._bindings.get(key, self._default)

    def has_key(self, key: K) -> bool:
        return (not self._is_bot) and (key in self._bindings)

    def set(self, key: K, value: V) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return self
        if self._smash_bottom and value.is_bottom():
            return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
        cur = self._bindings.get(key, self._default)
        if cur == value:
            return self
        nxt = dict(self._bindings)
        if value == self._default:
            nxt.pop(key, None)
        else:
            nxt[key] = value
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def update_many(self, updates: Mapping[K, V]) -> FunctionalEnv[K, V]:
        if self._is_bot or not updates:
            return self
        nxt = dict(self._bindings)
        changed = False
        for k, v in updates.items():
            if self._smash_bottom and v.is_bottom():
                return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
            cur = nxt.get(k, self._default)
            if cur != v:
                changed = True
                if v == self._default:
                    nxt.pop(k, None)
                else:
                    nxt[k] = v
        if not changed:
            return self
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def forget(self, key: K) -> FunctionalEnv[K, V]:
        if self._is_bot or key not in self._bindings:
            return self
        nxt = dict(self._bindings)
        del nxt[key]
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def forget_many(self, keys: Iterable[K]) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return self
        key_set = set(keys)
        if not (key_set & self._bindings.keys()):
            return self
        nxt = {k: v for k, v in self._bindings.items() if k not in key_set}
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def restrict(self, keep_keys: Iterable[K]) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return self
        keep = set(keep_keys)
        if set(self._bindings.keys()) <= keep:
            return self
        nxt = {k: v for k, v in self._bindings.items() if k in keep}
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def map_values(self, fn: Callable[[K, V], V]) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return self
        nxt: Dict[K, V] = {}
        for k, v in self._bindings.items():
            nv = fn(k, v)
            if self._smash_bottom and nv.is_bottom():
                return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
            if nv != self._default:
                nxt[k] = nv
        return FunctionalEnv._from_clean(nxt, self._default, self._smash_bottom)

    def keys(self) -> Iterable[K]:
        return self._bindings.keys()

    def items(self) -> Iterable[Tuple[K, V]]:
        return self._bindings.items()

    def as_dict(self) -> Dict[K, V]:
        return dict(self._bindings)

    @classmethod
    def _from_clean(
        cls, cleaned: Dict[K, V], default_value: V, smash_bottom: bool
    ) -> FunctionalEnv[K, V]:
        obj = cls.__new__(cls)
        obj._bindings = cleaned
        obj._default = default_value
        obj._is_bot = False
        obj._smash_bottom = smash_bottom
        return obj

    def leq(self, other: FunctionalEnv[K, V]) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        if self._bindings is other._bindings:
            return True

        if self._default.is_top() and other._default.is_top():
            # Any key in other must also be <= in self; keys missing in self are Top
            for k, v2 in other._bindings.items():
                v1 = self._bindings.get(k)
                if v1 is None:
                    if not v2.is_top():
                        return False
                elif v1 is not v2 and not v1.leq(v2):
                    return False
            return True

        all_keys = self._bindings.keys() | other._bindings.keys()
        for k in all_keys:
            v1 = self._bindings.get(k, self._default)
            v2 = other._bindings.get(k, other._default)
            if v1 is not v2 and not v1.leq(v2):
                return False
        if not self._default.leq(other._default):
            return False
        return True

    def _combine(
        self,
        other: FunctionalEnv[K, V],
        op: Callable[[V, V], V],
        default_is_absorbing: bool,
    ) -> FunctionalEnv[K, V]:
        nxt: Dict[K, V] = {}
        new_default = self._default if self._default == other._default else op(self._default, other._default)
        if default_is_absorbing and new_default.is_top():
            keys = self._bindings.keys() & other._bindings.keys()
        else:
            keys = self._bindings.keys() | other._bindings.keys()

        for k in keys:
            v1 = self._bindings.get(k, self._default)
            v2 = other._bindings.get(k, other._default)
            res = v1 if v1 is v2 else op(v1, v2)
            if self._smash_bottom and res.is_bottom():
                return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
            if res != new_default:
                nxt[k] = res
        return FunctionalEnv._from_clean(nxt, new_default, self._smash_bottom)

    def join(self, other: FunctionalEnv[K, V]) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        if self._bindings is other._bindings and self._default == other._default:
            return self
        return self._combine(other, lambda a, b: a.join(b), default_is_absorbing=True)

    def meet(self, other: FunctionalEnv[K, V]) -> FunctionalEnv[K, V]:
        if self._is_bot or other._is_bot:
            return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
        if self._bindings is other._bindings and self._default == other._default:
            return self
        return self._combine(other, lambda a, b: a.meet(b), default_is_absorbing=False)

    def widen(self, other: FunctionalEnv[K, V]) -> FunctionalEnv[K, V]:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        if self._bindings is other._bindings and self._default == other._default:
            return self
        return self._combine(other, lambda a, b: a.widen(b), default_is_absorbing=True)

    def narrow(self, other: FunctionalEnv[K, V]) -> FunctionalEnv[K, V]:
        if self._is_bot or other._is_bot:
            return FunctionalEnv.bottom_env(self._default, smash_bottom=self._smash_bottom)
        if self._bindings is other._bindings and self._default == other._default:
            return self
        return self._combine(other, lambda a, b: a.narrow(b), default_is_absorbing=False)

    def __len__(self) -> int:
        return len(self._bindings)

    def __iter__(self) -> Iterator[K]:
        return iter(self._bindings)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FunctionalEnv):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return self._default == other._default and self._bindings == other._bindings

    def __repr__(self) -> str:
        if self._is_bot:
            return "Env(Bottom)"
        if not self._bindings:
            return f"Env(default={self._default!r})"
        pairs = ", ".join(f"{k}: {v}" for k, v in sorted(self._bindings.items(), key=lambda kv: str(kv[0])))
        return f"Env({{{pairs}}})"


def _make_bottom_like(val: V) -> V:
    """Best-effort bottom constructor from an existing domain instance."""
    cls = type(val)
    if hasattr(cls, "bottom"):
        try:
            return cls.bottom()  # type: ignore[return-value, attr-defined]
        except TypeError:
            pass
    # Fall back to meet with bottom if subclass provides instance factory
    if hasattr(val, "bottom_like"):
        return val.bottom_like()  # type: ignore[return-value, attr-defined]
    return val


ReducerFn = Callable[[Tuple[AbstractDomain[Any], ...]], Tuple[AbstractDomain[Any], ...]]


class ReducedProductDomain(AbstractDomain["ReducedProductDomain"]):
    """Generic reduced product over a tuple of component domains with fixpoint reduction.

    Enforces smash-bottom semantics (if any component is bottom, the entire product
    is bottom) and iterates reduction operators until convergence after ``meet``,
    ``narrow``, and ``with_components``. Widening applies component-wise widening
    without forced cross-domain reduction by default to guarantee finite convergence.
    """

    __slots__ = ("_components", "_reducers", "_reduce_on_join", "_reduce_on_widen", "_is_bot")

    def __init__(
        self,
        components: Sequence[AbstractDomain[Any]],
        reducers: Sequence[ReducerFn] = (),
        *,
        reduce_on_join: bool = False,
        reduce_on_widen: bool = False,
        is_bottom: bool = False,
        apply_reduce: bool = True,
    ) -> None:
        self._reducers: Tuple[ReducerFn, ...] = tuple(reducers)
        self._reduce_on_join = reduce_on_join
        self._reduce_on_widen = reduce_on_widen
        comps = tuple(components)
        if is_bottom or any(c.is_bottom() for c in comps):
            self._is_bot = True
            self._components: Tuple[AbstractDomain[Any], ...] = comps
            return
        self._is_bot = False
        self._components = self._run_reducers(comps) if (apply_reduce and self._reducers) else comps
        if any(c.is_bottom() for c in self._components):
            self._is_bot = True

    def _run_reducers(
        self, comps: Tuple[AbstractDomain[Any], ...]
    ) -> Tuple[AbstractDomain[Any], ...]:
        cur = comps
        max_rounds = max(1, len(self._reducers) * 3)
        for _ in range(max_rounds):
            prev = cur
            for red in self._reducers:
                cur = tuple(red(cur))
                if any(c.is_bottom() for c in cur):
                    return cur
            if cur == prev:
                break
        return cur

    @property
    def components(self) -> Tuple[AbstractDomain[Any], ...]:
        return self._components

    def component(self, idx: int) -> AbstractDomain[Any]:
        return self._components[idx]

    def reduce(self) -> ReducedProductDomain:
        if self._is_bot or not self._reducers:
            return self
        return ReducedProductDomain(
            self._components,
            self._reducers,
            reduce_on_join=self._reduce_on_join,
            reduce_on_widen=self._reduce_on_widen,
            apply_reduce=True,
        )

    def with_components(self, components: Sequence[AbstractDomain[Any]]) -> ReducedProductDomain:
        return ReducedProductDomain(
            components,
            self._reducers,
            reduce_on_join=self._reduce_on_join,
            reduce_on_widen=self._reduce_on_widen,
            apply_reduce=True,
        )

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and all(c.is_top() for c in self._components)

    def leq(self, other: ReducedProductDomain) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        return all(c1.leq(c2) for c1, c2 in zip(self._components, other._components))

    def _combine(
        self,
        other: ReducedProductDomain,
        op: Callable[[AbstractDomain[Any], AbstractDomain[Any]], AbstractDomain[Any]],
        should_reduce: bool,
    ) -> ReducedProductDomain:
        nxt = tuple(op(c1, c2) for c1, c2 in zip(self._components, other._components))
        return ReducedProductDomain(
            nxt,
            self._reducers,
            reduce_on_join=self._reduce_on_join,
            reduce_on_widen=self._reduce_on_widen,
            apply_reduce=should_reduce,
        )

    def join(self, other: ReducedProductDomain) -> ReducedProductDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return self._combine(other, lambda a, b: a.join(b), self._reduce_on_join)

    def meet(self, other: ReducedProductDomain) -> ReducedProductDomain:
        if self._is_bot or other._is_bot:
            return ReducedProductDomain(
                self._components,
                self._reducers,
                reduce_on_join=self._reduce_on_join,
                reduce_on_widen=self._reduce_on_widen,
                is_bottom=True,
            )
        return self._combine(other, lambda a, b: a.meet(b), True)

    def widen(self, other: ReducedProductDomain) -> ReducedProductDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return self._combine(other, lambda a, b: a.widen(b), self._reduce_on_widen)

    def narrow(self, other: ReducedProductDomain) -> ReducedProductDomain:
        if self._is_bot or other._is_bot:
            return ReducedProductDomain(
                self._components,
                self._reducers,
                reduce_on_join=self._reduce_on_join,
                reduce_on_widen=self._reduce_on_widen,
                is_bottom=True,
            )
        return self._combine(other, lambda a, b: a.narrow(b), True)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReducedProductDomain):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return self._components == other._components

    def __hash__(self) -> int:
        return hash((self._is_bot, () if self._is_bot else self._components))

    def __repr__(self) -> str:
        if self._is_bot:
            return "ReducedProduct(Bottom)"
        inner = " x ".join(repr(c) for c in self._components)
        return f"ReducedProduct({inner})"


TraceToken = str
TraceKey = Tuple[TraceToken, ...]


class TracePartitionDomain(AbstractDomain["TracePartitionDomain[S]"], Generic[S]):
    """Bounded disjunctive trace partitioning domain indexed by path-predicate tokens.

    Maintains up to ``max_partitions`` distinct abstract states tagged by path
    predicate history tuples ``TraceKey``. When the partition budget is exceeded,
    partitions sharing the longest common predicate prefix are coalesced via ``join``.
    """

    __slots__ = ("_partitions", "_max_partitions", "_seed_bottom", "_seed_top")

    def __init__(
        self,
        partitions: Optional[Mapping[TraceKey, S]] = None,
        *,
        max_partitions: int = 8,
        seed_bottom: Optional[S] = None,
        seed_top: Optional[S] = None,
    ) -> None:
        self._max_partitions = max(1, max_partitions)
        self._seed_bottom = seed_bottom
        self._seed_top = seed_top
        cleaned: Dict[TraceKey, S] = {}
        if partitions:
            for k, st in partitions.items():
                if not st.is_bottom():
                    if k in cleaned:
                        cleaned[k] = cleaned[k].join(st)
                    else:
                        cleaned[k] = st
        self._partitions: Dict[TraceKey, S] = self._coalesce(cleaned, self._max_partitions)

    @classmethod
    def single(
        cls,
        state: S,
        *,
        key: TraceKey = (),
        max_partitions: int = 8,
        seed_bottom: Optional[S] = None,
        seed_top: Optional[S] = None,
    ) -> TracePartitionDomain[S]:
        if state.is_bottom():
            return cls({}, max_partitions=max_partitions, seed_bottom=seed_bottom or state, seed_top=seed_top)
        return cls({key: state}, max_partitions=max_partitions, seed_bottom=seed_bottom, seed_top=seed_top)

    @classmethod
    def bottom_like(cls, sample: TracePartitionDomain[S]) -> TracePartitionDomain[S]:
        return cls(
            {},
            max_partitions=sample._max_partitions,
            seed_bottom=sample._seed_bottom,
            seed_top=sample._seed_top,
        )

    @staticmethod
    def _prefix_len(a: TraceKey, b: TraceKey) -> int:
        lim = min(len(a), len(b))
        idx = 0
        while idx < lim and a[idx] == b[idx]:
            idx += 1
        return idx

    @classmethod
    def _coalesce(cls, parts: Dict[TraceKey, S], limit: int) -> Dict[TraceKey, S]:
        if len(parts) <= limit:
            return parts
        cur = dict(parts)
        while len(cur) > limit:
            keys = sorted(cur.keys())
            best_pair: Tuple[TraceKey, TraceKey] = (keys[0], keys[1])
            best_score = (-1, -len(keys[0]) - len(keys[1]))
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    plen = cls._prefix_len(keys[i], keys[j])
                    score = (plen, -(len(keys[i]) + len(keys[j])))
                    if score > best_score:
                        best_score = score
                        best_pair = (keys[i], keys[j])
            k1, k2 = best_pair
            s1 = cur.pop(k1)
            s2 = cur.pop(k2)
            lcp = k1[: cls._prefix_len(k1, k2)]
            merged = s1.join(s2)
            if lcp in cur:
                cur[lcp] = cur[lcp].join(merged)
            else:
                cur[lcp] = merged
        return cur

    @property
    def partitions(self) -> Dict[TraceKey, S]:
        return dict(self._partitions)

    @property
    def max_partitions(self) -> int:
        return self._max_partitions

    def is_bottom(self) -> bool:
        return len(self._partitions) == 0

    def is_top(self) -> bool:
        return any(st.is_top() for st in self._partitions.values())

    def collapse(self) -> S:
        """Join all active trace partitions into a single abstract state."""
        if not self._partitions:
            if self._seed_bottom is not None:
                return self._seed_bottom
            raise ValueError("Cannot collapse empty TracePartitionDomain without seed_bottom")
        it = iter(self._partitions.values())
        acc = next(it)
        for st in it:
            acc = acc.join(st)
        return acc

    def collapsed_domain(self) -> TracePartitionDomain[S]:
        if self.is_bottom():
            return self
        return TracePartitionDomain.single(
            self.collapse(),
            key=(),
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom,
            seed_top=self._seed_top,
        )

    def append_token(self, token: TraceToken, max_history: int = 4) -> TracePartitionDomain[S]:
        """Extend each partition key with a path predicate token (sliding window)."""
        if self.is_bottom():
            return self
        nxt: Dict[TraceKey, S] = {}
        for k, st in self._partitions.items():
            nk = (k + (token,))[-max_history:]
            nxt[nk] = nxt[nk].join(st) if nk in nxt else st
        return TracePartitionDomain(
            nxt,
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom,
            seed_top=self._seed_top,
        )

    def map_states(self, fn: Callable[[S], S]) -> TracePartitionDomain[S]:
        """Apply a transfer function independently to each trace partition."""
        if self.is_bottom():
            return self
        nxt: Dict[TraceKey, S] = {}
        for k, st in self._partitions.items():
            res = fn(st)
            if not res.is_bottom():
                nxt[k] = res
        return TracePartitionDomain(
            nxt,
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom,
            seed_top=self._seed_top,
        )

    def leq(self, other: TracePartitionDomain[S]) -> bool:
        if self.is_bottom():
            return True
        if other.is_bottom():
            return False
        if other.is_top():
            return True
        for k1, s1 in self._partitions.items():
            if k1 in other._partitions:
                if s1.leq(other._partitions[k1]):
                    continue
                return False
            # Sound subsumption: s1 must be <= at least one existing partition in other
            if not any(s1.leq(s2) for s2 in other._partitions.values()):
                return False
        return True

    def join(self, other: TracePartitionDomain[S]) -> TracePartitionDomain[S]:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        nxt = dict(self._partitions)
        for k, s2 in other._partitions.items():
            nxt[k] = nxt[k].join(s2) if k in nxt else s2
        return TracePartitionDomain(
            nxt,
            max_partitions=max(self._max_partitions, other._max_partitions),
            seed_bottom=self._seed_bottom or other._seed_bottom,
            seed_top=self._seed_top or other._seed_top,
        )

    def meet(self, other: TracePartitionDomain[S]) -> TracePartitionDomain[S]:
        if self.is_bottom() or other.is_bottom():
            return TracePartitionDomain.bottom_like(self)
        # Disjunctive meet distributes over pairs of compatible partitions
        nxt: Dict[TraceKey, S] = {}
        common = self._partitions.keys() & other._partitions.keys()
        if common and set(self._partitions.keys()) == set(other._partitions.keys()):
            for k in common:
                m = self._partitions[k].meet(other._partitions[k])
                if not m.is_bottom():
                    nxt[k] = m
        else:
            for k1, s1 in self._partitions.items():
                for k2, s2 in other._partitions.items():
                    m = s1.meet(s2)
                    if not m.is_bottom():
                        key = k1 if len(k1) >= len(k2) else k2
                        nxt[key] = nxt[key].join(m) if key in nxt else m
        return TracePartitionDomain(
            nxt,
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom or other._seed_bottom,
            seed_top=self._seed_top or other._seed_top,
        )

    def widen(self, other: TracePartitionDomain[S]) -> TracePartitionDomain[S]:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        # When partition keys match exactly, widen pointwise; otherwise collapse to () to force convergence
        if self._partitions.keys() == other._partitions.keys():
            nxt = {k: self._partitions[k].widen(other._partitions[k]) for k in self._partitions}
            return TracePartitionDomain(
                nxt,
                max_partitions=self._max_partitions,
                seed_bottom=self._seed_bottom or other._seed_bottom,
                seed_top=self._seed_top or other._seed_top,
            )
        w = self.collapse().widen(other.collapse())
        return TracePartitionDomain.single(
            w,
            key=(),
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom or other._seed_bottom,
            seed_top=self._seed_top or other._seed_top,
        )

    def narrow(self, other: TracePartitionDomain[S]) -> TracePartitionDomain[S]:
        if self.is_bottom() or other.is_bottom():
            return TracePartitionDomain.bottom_like(self)
        if self._partitions.keys() == other._partitions.keys():
            nxt = {k: self._partitions[k].narrow(other._partitions[k]) for k in self._partitions}
            return TracePartitionDomain(
                nxt,
                max_partitions=self._max_partitions,
                seed_bottom=self._seed_bottom or other._seed_bottom,
                seed_top=self._seed_top or other._seed_top,
            )
        n = self.collapse().narrow(other.collapse())
        return TracePartitionDomain.single(
            n,
            key=(),
            max_partitions=self._max_partitions,
            seed_bottom=self._seed_bottom or other._seed_bottom,
            seed_top=self._seed_top or other._seed_top,
        )

    def __len__(self) -> int:
        return len(self._partitions)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TracePartitionDomain):
            return False
        return self._partitions == other._partitions

    def __repr__(self) -> str:
        if self.is_bottom():
            return "TracePartition(Bottom)"
        items = ", ".join(f"{list(k)}: {v.short_str()}" for k, v in sorted(self._partitions.items()))
        return f"TracePartition([{items}])"
