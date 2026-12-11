"""Abstract state representation and complete IR opcode abstract transformer.

Implements:
- :class:`ScalarValue`: Reduced numeric domain combining ``StridedInterval``,
  ``BitmaskDomain``, and ``SignDomain``
- :class:`SingleAbstractState`: Product of ``FunctionalEnv[str, ScalarValue]``,
  ``OctagonDomain``, ``HeapDomain``, and ``ConcurrencyDomain``
- :class:`AbstractState`: Disjunctive ``TracePartitionDomain[SingleAbstractState]``
- :class:`AbstractTransformer`: Sound abstract execution for every ``IROpcode``,
  edge condition refinement, and diagnostic generation
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..core.config import AbstractInterpConfig
from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Diagnostic,
    EngineSource,
    WitnessStep,
)
from ..core.source import SourceSpan
from ..core.types import (
    ArrayType,
    AtomicType,
    BoolType,
    DataLayout,
    EnumType,
    IntType,
    LockKind,
    LockType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    UnionType,
)
from ..frontend.ir import (
    AtomicRMWOp,
    BasicBlock,
    IRConst,
    IRFunction,
    IRFunctionRef,
    IRGlobalRef,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRUndef,
    IRValue,
    MemoryOrder,
)
from ..frontend.points_to_prepass import MemoryRegionKind, PointsToResult
from .bitmask import BitmaskDomain, SignBits, SignDomain, reduce_bitmask_sign_interval
from .concurrency_domain import ConcurrencyDomain, EscapeState, LockMode
from .congruence import CongruenceDomain, StridedInterval
from .heap_domain import (
    AbstractMemValue,
    AbstractPtr,
    AllocSiteState,
    Cardinality,
    HeapDomain,
    HeapHazard,
    InitState,
    Nullability,
    OwnershipState,
    PtrTarget,
    TypestateFlag,
)
from .interval import (
    DEFAULT_THRESHOLDS,
    NEG_INF,
    POS_INF,
    Interval,
    OverflowStatus,
    TernaryTruth,
    is_inf,
)
from .lattice import AbstractDomain, FunctionalEnv, TraceKey, TracePartitionDomain
from .octagon import OctagonDomain

SIZE_MAX_64 = (1 << 64) - 1


def _type_bit_width(ir_type: Optional[Type]) -> int:
    if isinstance(ir_type, BoolType):
        return 1
    if isinstance(ir_type, IntType):
        return ir_type.bit_width
    if isinstance(ir_type, PointerType):
        return 64
    if isinstance(ir_type, EnumType):
        return 32
    return 64


def _type_is_signed(ir_type: Optional[Type]) -> bool:
    if isinstance(ir_type, BoolType):
        return False
    if isinstance(ir_type, IntType):
        return ir_type.signed
    if isinstance(ir_type, PointerType):
        return False
    if isinstance(ir_type, EnumType):
        return True
    return True


def val_key(fn_name: str, reg: IRRegister) -> str:
    return f"{fn_name}:{reg.full_name}"


def oct_var_for(reg_key: str) -> str:
    return reg_key


@dataclass(frozen=True, slots=True)
class ScalarValue(AbstractDomain["ScalarValue"]):
    """Reduced numeric abstraction: ``StridedInterval x BitmaskDomain x SignDomain``."""

    strided: StridedInterval
    bitmask: BitmaskDomain
    sign: SignDomain
    bit_width: int = 64
    signed: bool = True

    def __post_init__(self) -> None:
        w = max(1, int(self.bit_width))
        object.__setattr__(self, "bit_width", w)
        if self.strided.is_bottom() or self.bitmask.is_bottom() or self.sign.is_bottom():
            object.__setattr__(self, "strided", StridedInterval.bottom())
            object.__setattr__(self, "bitmask", BitmaskDomain.bottom(w))
            object.__setattr__(self, "sign", SignDomain.bottom())
            return

        bm = self.bitmask.resize(w, signed=self.signed) if self.bitmask.bit_width != w else self.bitmask
        sg = self.sign
        iv = self.strided.interval
        cg = self.strided.congruence

        for _ in range(2):
            bm, sg, iv = reduce_bitmask_sign_interval(bm, sg, iv, signed=self.signed)
            if iv.is_bottom():
                object.__setattr__(self, "strided", StridedInterval.bottom())
                object.__setattr__(self, "bitmask", BitmaskDomain.bottom(w))
                object.__setattr__(self, "sign", SignDomain.bottom())
                return
            st = StridedInterval(iv, cg)
            if st.is_bottom():
                object.__setattr__(self, "strided", StridedInterval.bottom())
                object.__setattr__(self, "bitmask", BitmaskDomain.bottom(w))
                object.__setattr__(self, "sign", SignDomain.bottom())
                return
            iv = st.interval
            cg = st.congruence

        object.__setattr__(self, "strided", StridedInterval(iv, cg))
        object.__setattr__(self, "bitmask", bm)
        object.__setattr__(self, "sign", sg)

    @classmethod
    def bottom(cls, bit_width: int = 64, signed: bool = True) -> ScalarValue:
        return cls(
            StridedInterval.bottom(),
            BitmaskDomain.bottom(bit_width),
            SignDomain.bottom(),
            bit_width=bit_width,
            signed=signed,
        )

    @classmethod
    def top(cls, bit_width: int = 64, signed: bool = True) -> ScalarValue:
        return cls(
            StridedInterval.top(),
            BitmaskDomain.top(bit_width),
            SignDomain.top(),
            bit_width=bit_width,
            signed=signed,
        )

    @classmethod
    def const(cls, value: int, bit_width: int = 64, signed: bool = True) -> ScalarValue:
        return cls(
            StridedInterval.const(value),
            BitmaskDomain.const(value, bit_width),
            SignDomain.from_const(value),
            bit_width=bit_width,
            signed=signed,
        )

    @classmethod
    def from_type(cls, ir_type: Type) -> ScalarValue:
        w = _type_bit_width(ir_type)
        s = _type_is_signed(ir_type)
        return cls(
            StridedInterval.from_type(ir_type),
            BitmaskDomain.from_type(ir_type),
            SignDomain.top(),
            bit_width=w,
            signed=s,
        )

    @classmethod
    def from_interval(
        cls, iv: Interval, bit_width: int = 64, signed: bool = True
    ) -> ScalarValue:
        return cls(
            StridedInterval.from_interval(iv),
            BitmaskDomain.top(bit_width),
            SignDomain.from_interval(iv),
            bit_width=bit_width,
            signed=signed,
        )

    @property
    def interval(self) -> Interval:
        return self.strided.interval

    def is_bottom(self) -> bool:
        return self.strided.is_bottom()

    def is_top(self) -> bool:
        return self.strided.is_top() and self.bitmask.is_top() and self.sign.is_top()

    def leq(self, other: ScalarValue) -> bool:
        if self.is_bottom() or other.is_top():
            return True
        if other.is_bottom() or self.is_top():
            return False
        return (
            self.strided.leq(other.strided)
            and self.bitmask.leq(other.bitmask)
            and self.sign.leq(other.sign)
        )

    def join(self, other: ScalarValue) -> ScalarValue:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        w = max(self.bit_width, other.bit_width)
        return ScalarValue(
            self.strided.join(other.strided),
            self.bitmask.join(other.bitmask),
            self.sign.join(other.sign),
            bit_width=w,
            signed=self.signed and other.signed,
        )

    def meet(self, other: ScalarValue) -> ScalarValue:
        if self.is_bottom() or other.is_bottom():
            return ScalarValue.bottom(self.bit_width, self.signed)
        w = max(self.bit_width, other.bit_width)
        return ScalarValue(
            self.strided.meet(other.strided),
            self.bitmask.meet(other.bitmask),
            self.sign.meet(other.sign),
            bit_width=w,
            signed=self.signed and other.signed,
        )

    def widen(self, other: ScalarValue) -> ScalarValue:
        return self.widen_with_thresholds(other, thresholds=DEFAULT_THRESHOLDS)

    def widen_with_thresholds(
        self, other: ScalarValue, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> ScalarValue:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        w = max(self.bit_width, other.bit_width)
        return ScalarValue(
            self.strided.widen_with_thresholds(other.strided, thresholds),
            self.bitmask.widen(other.bitmask),
            self.sign.widen(other.sign),
            bit_width=w,
            signed=self.signed and other.signed,
        )

    def narrow(self, other: ScalarValue) -> ScalarValue:
        if self.is_bottom() or other.is_bottom():
            return ScalarValue.bottom(self.bit_width, self.signed)
        w = max(self.bit_width, other.bit_width)
        return ScalarValue(
            self.strided.narrow(other.strided),
            self.bitmask.narrow(other.bitmask),
            self.sign.narrow(other.sign),
            bit_width=w,
            signed=self.signed and other.signed,
        )

    def narrow_bounded(self, other: ScalarValue) -> ScalarValue:
        if self.is_bottom() or other.is_bottom():
            return ScalarValue.bottom(self.bit_width, self.signed)
        w = max(self.bit_width, other.bit_width)
        return ScalarValue(
            self.strided.narrow_bounded(other.strided),
            self.bitmask.narrow(other.bitmask),
            self.sign.narrow(other.sign),
            bit_width=w,
            signed=self.signed and other.signed,
        )

    def wrap_for_type(self, ir_type: Type) -> ScalarValue:
        if self.is_bottom():
            return self
        w = _type_bit_width(ir_type)
        s = _type_is_signed(ir_type)
        st = self.strided.wrap(w, s)
        bm = self.bitmask.resize(w, signed=s)
        return ScalarValue(st, bm, SignDomain.from_interval(st.interval), bit_width=w, signed=s)

    def __str__(self) -> str:
        if self.is_bottom():
            return "Bottom"
        return str(self.strided)


_SCALAR_TOP = ScalarValue.top()
_SCALAR_BOT = ScalarValue.bottom()


class SingleAbstractState(AbstractDomain["SingleAbstractState"]):
    """Combined abstract state for one trace partition."""

    __slots__ = ("scalars", "octagon", "heap", "concurrency", "_is_bot")

    def __init__(
        self,
        scalars: Optional[FunctionalEnv[str, ScalarValue]] = None,
        octagon: Optional[OctagonDomain] = None,
        heap: Optional[HeapDomain] = None,
        concurrency: Optional[ConcurrencyDomain] = None,
        *,
        is_bottom: bool = False,
    ) -> None:
        if is_bottom:
            self._is_bot = True
            self.scalars = FunctionalEnv.bottom_env(_SCALAR_TOP)
            self.octagon = OctagonDomain.bottom()
            self.heap = HeapDomain.bottom()
            self.concurrency = ConcurrencyDomain.bottom()
            return
        sc = scalars if scalars is not None else FunctionalEnv.top_env(_SCALAR_TOP)
        oc = octagon if octagon is not None else OctagonDomain.top()
        hp = heap if heap is not None else HeapDomain.top()
        cc = concurrency if concurrency is not None else ConcurrencyDomain.top()
        if sc.is_bottom() or oc.is_bottom() or hp.is_bottom() or cc.is_bottom():
            self._is_bot = True
            self.scalars = FunctionalEnv.bottom_env(_SCALAR_TOP)
            self.octagon = OctagonDomain.bottom()
            self.heap = HeapDomain.bottom()
            self.concurrency = ConcurrencyDomain.bottom()
            return
        self._is_bot = False
        self.scalars = sc
        self.octagon = oc
        self.heap = hp
        self.concurrency = cc

    @classmethod
    def bottom(cls) -> SingleAbstractState:
        return cls(is_bottom=True)

    @classmethod
    def top(cls) -> SingleAbstractState:
        return cls()

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (
            not self._is_bot
            and self.scalars.is_top()
            and self.octagon.is_top()
            and self.heap.is_top()
            and self.concurrency.is_top()
        )

    def get_scalar(self, key: str) -> ScalarValue:
        if self._is_bot:
            return _SCALAR_BOT
        sc = self.scalars.get(key)
        if self.octagon.has_var(key):
            oiv = self.octagon.extract_interval(key)
            if not oiv.is_top():
                sc = sc.meet(ScalarValue.from_interval(oiv, sc.bit_width, sc.signed))
        return sc

    def set_scalar(self, key: str, val: ScalarValue, *, sync_oct: bool = True) -> SingleAbstractState:
        if self._is_bot:
            return self
        if val.is_bottom():
            return SingleAbstractState.bottom()
        nxt_sc = self.scalars.set(key, val)
        nxt_oct = self.octagon
        if sync_oct:
            nxt_oct = nxt_oct.assign_interval(key, val.interval)
        return SingleAbstractState(nxt_sc, nxt_oct, self.heap, self.concurrency)

    def reduce_scalar_octagon(self, key: str) -> SingleAbstractState:
        if self._is_bot or not self.octagon.has_var(key):
            return self
        oiv = self.octagon.extract_interval(key)
        sc = self.scalars.get(key)
        merged = sc.meet(ScalarValue.from_interval(oiv, sc.bit_width, sc.signed))
        if merged.is_bottom():
            return SingleAbstractState.bottom()
        nxt_oct = self.octagon.assume_interval(key, merged.interval)
        return SingleAbstractState(self.scalars.set(key, merged), nxt_oct, self.heap, self.concurrency)

    def leq(self, other: SingleAbstractState) -> bool:
        if self._is_bot:
            return True
        if other._is_bot:
            return False
        return (
            self.scalars.leq(other.scalars)
            and self.octagon.leq(other.octagon)
            and self.heap.leq(other.heap)
            and self.concurrency.leq(other.concurrency)
        )

    def join(self, other: SingleAbstractState) -> SingleAbstractState:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return SingleAbstractState(
            self.scalars.join(other.scalars),
            self.octagon.join(other.octagon),
            self.heap.join(other.heap),
            self.concurrency.join(other.concurrency),
        )

    def meet(self, other: SingleAbstractState) -> SingleAbstractState:
        if self._is_bot or other._is_bot:
            return SingleAbstractState.bottom()
        return SingleAbstractState(
            self.scalars.meet(other.scalars),
            self.octagon.meet(other.octagon),
            self.heap.meet(other.heap),
            self.concurrency.meet(other.concurrency),
        )

    def widen(self, other: SingleAbstractState) -> SingleAbstractState:
        return self.widen_with_thresholds(other, DEFAULT_THRESHOLDS)

    def widen_with_thresholds(
        self, other: SingleAbstractState, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> SingleAbstractState:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        # Widen scalars manually with thresholds
        if self.scalars.is_bottom():
            w_sc = other.scalars
        elif other.scalars.is_bottom():
            w_sc = self.scalars
        else:
            keys = self.scalars.as_dict().keys() & other.scalars.as_dict().keys()
            new_b: Dict[str, ScalarValue] = {}
            for k in keys:
                new_b[k] = self.scalars.get(k).widen_with_thresholds(other.scalars.get(k), thresholds)
            w_sc = FunctionalEnv(new_b, default_value=_SCALAR_TOP)
        return SingleAbstractState(
            w_sc,
            self.octagon.widen_with_thresholds(other.octagon, thresholds),
            self.heap.widen(other.heap),
            self.concurrency.widen(other.concurrency),
        )

    def narrow(self, other: SingleAbstractState) -> SingleAbstractState:
        if self._is_bot or other._is_bot:
            return SingleAbstractState.bottom()
        return SingleAbstractState(
            self.scalars.narrow(other.scalars),
            self.octagon.narrow(other.octagon),
            self.heap.narrow(other.heap),
            self.concurrency.narrow(other.concurrency),
        )

    def narrow_bounded(self, other: SingleAbstractState) -> SingleAbstractState:
        if self._is_bot or other._is_bot:
            return SingleAbstractState.bottom()
        if self.scalars.is_bottom() or other.scalars.is_bottom():
            return SingleAbstractState.bottom()
        b1 = self.scalars.as_dict()
        b2 = other.scalars.as_dict()
        nxt: Dict[str, ScalarValue] = {}
        for k in b1.keys() | b2.keys():
            nxt[k] = self.scalars.get(k).narrow_bounded(other.scalars.get(k))
        return SingleAbstractState(
            FunctionalEnv(nxt, default_value=_SCALAR_TOP),
            self.octagon.narrow_bounded(other.octagon),
            self.heap.narrow(other.heap),
            self.concurrency.narrow(other.concurrency),
        )

    def short_str(self) -> str:
        if self._is_bot:
            return "Bottom"
        return (
            f"State(scalars={len(self.scalars)}, oct_vars={len(self.octagon.variables)}, "
            f"heap_sites={len(self.heap.sites)})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SingleAbstractState):
            return False
        if self._is_bot != other._is_bot:
            return False
        if self._is_bot:
            return True
        return (
            self.scalars == other.scalars
            and self.octagon == other.octagon
            and self.heap == other.heap
            and self.concurrency == other.concurrency
        )

    def __repr__(self) -> str:
        return self.short_str()


class AbstractState(AbstractDomain["AbstractState"]):
    """Top-level disjunctive trace-partitioned abstract state."""

    __slots__ = ("partitioned",)

    def __init__(self, partitioned: TracePartitionDomain[SingleAbstractState]) -> None:
        self.partitioned = partitioned

    @classmethod
    def bottom(cls, max_partitions: int = 8) -> AbstractState:
        return cls(
            TracePartitionDomain(
                {}, max_partitions=max_partitions, seed_bottom=SingleAbstractState.bottom()
            )
        )

    @classmethod
    def top(cls, max_partitions: int = 8) -> AbstractState:
        return cls(
            TracePartitionDomain.single(
                SingleAbstractState.top(),
                key=(),
                max_partitions=max_partitions,
                seed_bottom=SingleAbstractState.bottom(),
                seed_top=SingleAbstractState.top(),
            )
        )

    @classmethod
    def from_single(cls, single: SingleAbstractState, max_partitions: int = 8) -> AbstractState:
        return cls(
            TracePartitionDomain.single(
                single,
                key=(),
                max_partitions=max_partitions,
                seed_bottom=SingleAbstractState.bottom(),
                seed_top=SingleAbstractState.top(),
            )
        )

    def is_bottom(self) -> bool:
        return self.partitioned.is_bottom()

    def is_top(self) -> bool:
        return self.partitioned.is_top()

    def leq(self, other: AbstractState) -> bool:
        return self.partitioned.leq(other.partitioned)

    def join(self, other: AbstractState) -> AbstractState:
        return AbstractState(self.partitioned.join(other.partitioned))

    def meet(self, other: AbstractState) -> AbstractState:
        return AbstractState(self.partitioned.meet(other.partitioned))

    def widen(self, other: AbstractState) -> AbstractState:
        return self.widen_with_thresholds(other, DEFAULT_THRESHOLDS)

    def widen_with_thresholds(
        self, other: AbstractState, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> AbstractState:
        p1, p2 = self.partitioned, other.partitioned
        if p1.is_bottom():
            return other
        if p2.is_bottom():
            return self
        if p1.partitions.keys() == p2.partitions.keys():
            nxt = {
                k: p1.partitions[k].widen_with_thresholds(p2.partitions[k], thresholds)
                for k in p1.partitions
            }
            return AbstractState(
                TracePartitionDomain(
                    nxt,
                    max_partitions=p1.max_partitions,
                    seed_bottom=SingleAbstractState.bottom(),
                    seed_top=SingleAbstractState.top(),
                )
            )
        w = p1.collapse().widen_with_thresholds(p2.collapse(), thresholds)
        return AbstractState.from_single(w, max_partitions=p1.max_partitions)

    def narrow(self, other: AbstractState) -> AbstractState:
        return AbstractState(self.partitioned.narrow(other.partitioned))

    def narrow_bounded(self, other: AbstractState) -> AbstractState:
        p1, p2 = self.partitioned, other.partitioned
        if p1.is_bottom() or p2.is_bottom():
            return AbstractState.bottom(p1.max_partitions)
        if p1.partitions.keys() == p2.partitions.keys():
            nxt = {
                k: p1.partitions[k].narrow_bounded(p2.partitions[k])
                for k in p1.partitions
            }
            return AbstractState(
                TracePartitionDomain(
                    nxt,
                    max_partitions=p1.max_partitions,
                    seed_bottom=SingleAbstractState.bottom(),
                    seed_top=SingleAbstractState.top(),
                )
            )
        n = p1.collapse().narrow_bounded(p2.collapse())
        return AbstractState.from_single(n, max_partitions=p1.max_partitions)

    def collapse(self) -> SingleAbstractState:
        return self.partitioned.collapse()

    def collapsed(self) -> AbstractState:
        return AbstractState(self.partitioned.collapsed_domain())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AbstractState):
            return False
        return self.partitioned == other.partitioned

    def __repr__(self) -> str:
        return f"AbstractState({self.partitioned!r})"


@dataclass
class TransferContext:
    """Per-function metadata needed during abstract instruction transformation."""

    module: IRModule
    function: IRFunction
    points_to: PointsToResult
    config: AbstractInterpConfig
    layout: DataLayout
    def_map: Dict[IRRegister, Tuple[str, IRInstruction]]
    call_handler: Optional[
        Callable[
            [IRInstruction, SingleAbstractState, str],
            Tuple[List[SingleAbstractState], List[Diagnostic]],
        ]
    ] = None
    diagnostics: List[Diagnostic] = field(default_factory=list)
    witness_steps: List[WitnessStep] = field(default_factory=list)
    spawn_events: List[Tuple[str, SingleAbstractState, AbstractPtr]] = field(default_factory=list)


class AbstractTransformer:
    """Sound abstract interpreter over every Custom SSA :class:`IROpcode`."""

    def __init__(self, config: Optional[AbstractInterpConfig] = None, layout: Optional[DataLayout] = None) -> None:
        self.config = config or AbstractInterpConfig()
        self.layout = layout or DataLayout()

    # ------------------------------------------------------------------
    # Public Block / Instruction / Edge Entry Points
    # ------------------------------------------------------------------

    def execute_block(
        self,
        block: BasicBlock,
        in_state: AbstractState,
        ctx: TransferContext,
        pred_states: Optional[Dict[str, AbstractState]] = None,
    ) -> AbstractState:
        """Execute PHI nodes (per incoming edge) followed by all non-PHI instructions."""
        if in_state.is_bottom():
            return in_state

        cur = in_state
        if block.phis:
            cur = self.execute_phis(block, cur, ctx, pred_states or {})

        for ins in block.non_phis:
            if cur.is_bottom():
                break
            if ins.is_terminator:
                break
            cur = self.execute_instruction(ins, cur, block.label, ctx)
        return cur

    def execute_phis(
        self,
        block: BasicBlock,
        joined_in: AbstractState,
        ctx: TransferContext,
        pred_states: Dict[str, AbstractState],
    ) -> AbstractState:
        """Evaluate PHI nodes precisely across reachable incoming edges."""
        phis = block.phis
        if not phis or joined_in.is_bottom():
            return joined_in

        # Evaluate each incoming edge independently before joining so relational invariants survive
        if pred_states:
            edge_results: List[AbstractState] = []
            for pred_lbl in block.predecessors:
                p_state = pred_states.get(pred_lbl)
                if p_state is None or p_state.is_bottom():
                    continue
                updated = p_state.partitioned.map_states(
                    lambda s, pl=pred_lbl: self._apply_phi_edge(s, phis, pl, ctx)
                )
                edge_results.append(AbstractState(updated))
            if edge_results:
                acc = edge_results[0]
                for er in edge_results[1:]:
                    acc = acc.join(er)
                return acc

        return AbstractState(
            joined_in.partitioned.map_states(
                lambda s: self._apply_phi_fallback(s, phis, ctx)
            )
        )

    def _apply_phi_edge(
        self,
        s: SingleAbstractState,
        phis: Sequence[IRInstruction],
        pred_lbl: str,
        ctx: TransferContext,
    ) -> SingleAbstractState:
        cur = s
        updates: List[Tuple[str, ScalarValue, Optional[str], AbstractPtr]] = []
        for phi in phis:
            if phi.result is None:
                continue
            inc_val: Optional[IRValue] = None
            for b, v in phi.phi_incoming:
                if b == pred_lbl:
                    inc_val = v
                    break
            if inc_val is None:
                continue
            rk = val_key(ctx.function.name, phi.result)
            sc = self._eval_scalar(inc_val, cur, ctx)
            ptr = self._eval_ptr(inc_val, cur, ctx) if isinstance(phi.result.ir_type, PointerType) else AbstractPtr.bottom()
            src_var = val_key(ctx.function.name, inc_val) if isinstance(inc_val, IRRegister) else None
            updates.append((rk, sc, src_var, ptr))

        for rk, sc, src_var, ptr in updates:
            if src_var is not None and self.config.enable_octagon_domain:
                oct_d = cur.octagon.assign_var_plus_const(rk, src_var, 0).assume_interval(rk, sc.interval)
                cur = SingleAbstractState(cur.scalars.set(rk, sc), oct_d, cur.heap, cur.concurrency)
            else:
                cur = cur.set_scalar(rk, sc, sync_oct=self.config.enable_octagon_domain)
            if not ptr.is_bottom() and not ptr.is_top():
                cur = SingleAbstractState(cur.scalars, cur.octagon, cur.heap.set_ptr(rk, ptr), cur.concurrency)
        return cur

    def _apply_phi_fallback(
        self, s: SingleAbstractState, phis: Sequence[IRInstruction], ctx: TransferContext
    ) -> SingleAbstractState:
        cur = s
        for phi in phis:
            if phi.result is None:
                continue
            rk = val_key(ctx.function.name, phi.result)
            sc_acc = ScalarValue.bottom(_type_bit_width(phi.result.ir_type), _type_is_signed(phi.result.ir_type))
            ptr_acc = AbstractPtr.bottom()
            for _, v in phi.phi_incoming:
                if isinstance(v, IRUndef):
                    continue
                sc_acc = sc_acc.join(self._eval_scalar(v, cur, ctx))
                if isinstance(phi.result.ir_type, PointerType):
                    ptr_acc = ptr_acc.join(self._eval_ptr(v, cur, ctx))
            if sc_acc.is_bottom():
                sc_acc = ScalarValue.from_type(phi.result.ir_type)
            cur = cur.set_scalar(rk, sc_acc, sync_oct=self.config.enable_octagon_domain)
            if isinstance(phi.result.ir_type, PointerType) and not ptr_acc.is_bottom():
                cur = SingleAbstractState(cur.scalars, cur.octagon, cur.heap.set_ptr(rk, ptr_acc), cur.concurrency)
        return cur

    def execute_instruction(
        self,
        ins: IRInstruction,
        state: AbstractState,
        block_label: str,
        ctx: TransferContext,
    ) -> AbstractState:
        """Execute one non-terminator instruction across all active trace partitions."""
        if state.is_bottom():
            return state
        parts = state.partitioned.partitions
        n_parts = len(parts)
        nxt_parts: Dict[TraceKey, SingleAbstractState] = {}
        local_diags: List[Diagnostic] = []

        for key, single in parts.items():
            ns_res, diags = self._step_single(ins, single, block_label, ctx, part_count=n_parts)
            local_diags.extend(diags)
            if isinstance(ns_res, list):
                for idx_r, sub_ns in enumerate(ns_res):
                    if not sub_ns.is_bottom():
                        sub_k = key if len(ns_res) == 1 else (key + (f"ret_{idx_r}",))[-3:]
                        nxt_parts[sub_k] = (
                            nxt_parts[sub_k].join(sub_ns) if sub_k in nxt_parts else sub_ns
                        )
            elif not ns_res.is_bottom():
                nxt_parts[key] = ns_res

        # Deduplicate diagnostics across partitions at the same instruction
        self._emit_partition_diags(local_diags, n_parts, ctx)
        return AbstractState(
            TracePartitionDomain(
                nxt_parts,
                max_partitions=state.partitioned.max_partitions,
                seed_bottom=SingleAbstractState.bottom(),
                seed_top=SingleAbstractState.top(),
            )
        )

    def refine_terminator_edge(
        self,
        term: Optional[IRInstruction],
        src_block: str,
        dst_block: str,
        out_state: AbstractState,
        ctx: TransferContext,
    ) -> AbstractState:
        """Propagate state across a terminator edge ``src_block -> dst_block`` with branch refinement."""
        if term is None or out_state.is_bottom():
            return out_state

        if term.opcode == IROpcode.BR:
            return out_state

        if term.opcode in (IROpcode.UNREACHABLE, IROpcode.RET, IROpcode.THREAD_EXIT):
            return AbstractState.bottom(out_state.partitioned.max_partitions)

        if term.opcode == IROpcode.COND_BR and term.operands and len(term.targets) >= 2:
            t_lbl, f_lbl = term.targets[0], term.targets[1]
            cond_val = term.operands[0]
            if dst_block == t_lbl and dst_block == f_lbl:
                return out_state
            truth = dst_block == t_lbl
            refined = out_state.partitioned.map_states(
                lambda s: self._refine_cond_single(cond_val, truth, s, ctx)
            )
            if not refined.is_bottom() and self.config.disjunctive_branch_limit > 1:
                # Partition only on branching conditions that do not belong to trivial loop heads
                tok = f"{'T' if truth else 'F'}@{src_block}:{term.instr_id}"
                refined = refined.append_token(tok, max_history=3)
            return AbstractState(refined)

        if term.opcode == IROpcode.SWITCH and term.operands and term.targets:
            sw_val = term.operands[0]
            default_lbl = term.targets[0]
            matching_vals = [cv for cv, lbl in term.switch_cases if lbl == dst_block]
            if dst_block == default_lbl and not matching_vals:
                excluded = [cv for cv, _ in term.switch_cases]
                refined = out_state.partitioned.map_states(
                    lambda s: self._refine_switch_default(sw_val, excluded, s, ctx)
                )
                return AbstractState(refined)
            if matching_vals:
                refined = out_state.partitioned.map_states(
                    lambda s: self._refine_switch_cases(sw_val, matching_vals, s, ctx)
                )
                return AbstractState(refined)
            return out_state

        return out_state

    # ------------------------------------------------------------------
    # Single-Partition Instruction Dispatcher
    # ------------------------------------------------------------------

    def _step_single(
        self,
        ins: IRInstruction,
        s: SingleAbstractState,
        block_label: str,
        ctx: TransferContext,
        part_count: int = 1,
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        op = ins.opcode
        diags: List[Diagnostic] = []

        if op in (
            IROpcode.ADD,
            IROpcode.SUB,
            IROpcode.MUL,
            IROpcode.SDIV,
            IROpcode.UDIV,
            IROpcode.SREM,
            IROpcode.UREM,
            IROpcode.AND,
            IROpcode.OR,
            IROpcode.XOR,
            IROpcode.SHL,
            IROpcode.LSHR,
            IROpcode.ASHR,
        ):
            return self._step_binary(ins, s, ctx)

        if op in (IROpcode.NEG, IROpcode.NOT, IROpcode.LNOT):
            return self._step_unary(ins, s, ctx)

        if op in (
            IROpcode.CMP_EQ,
            IROpcode.CMP_NE,
            IROpcode.CMP_SLT,
            IROpcode.CMP_SLE,
            IROpcode.CMP_SGT,
            IROpcode.CMP_SGE,
            IROpcode.CMP_ULT,
            IROpcode.CMP_ULE,
            IROpcode.CMP_UGT,
            IROpcode.CMP_UGE,
        ):
            return self._step_cmp(ins, s, ctx)

        if op in (IROpcode.COPY, IROpcode.CAST):
            return self._step_copy_or_cast(ins, s, ctx)

        if op == IROpcode.SELECT:
            return self._step_select(ins, s, ctx)

        if op == IROpcode.ALLOCA:
            return self._step_alloca(ins, s, ctx)

        if op == IROpcode.MALLOC:
            return self._step_malloc(ins, s, ctx)

        if op == IROpcode.CALLOC:
            return self._step_calloc(ins, s, ctx)

        if op == IROpcode.REALLOC:
            return self._step_realloc(ins, s, ctx)

        if op == IROpcode.FREE:
            return self._step_free(ins, s, ctx)

        if op == IROpcode.GEP:
            return self._step_gep(ins, s, ctx)

        if op == IROpcode.PTR_DIFF:
            return self._step_ptr_diff(ins, s, ctx)

        if op == IROpcode.LOAD:
            return self._step_load(ins, s, ctx)

        if op == IROpcode.STORE:
            return self._step_store(ins, s, ctx)

        if op in (IROpcode.MEMCPY, IROpcode.MEMMOVE, IROpcode.MEMSET):
            return self._step_mem_intrinsic(ins, s, ctx)

        if op in (IROpcode.CALL, IROpcode.INDIRECT_CALL):
            return self._step_call(ins, s, block_label, ctx)

        if op in (
            IROpcode.THREAD_SPAWN,
            IROpcode.THREAD_JOIN,
            IROpcode.THREAD_DETACH,
            IROpcode.MUTEX_INIT,
            IROpcode.MUTEX_DESTROY,
            IROpcode.MUTEX_LOCK,
            IROpcode.MUTEX_TRYLOCK,
            IROpcode.MUTEX_UNLOCK,
            IROpcode.RWLOCK_RDLOCK,
            IROpcode.RWLOCK_WRLOCK,
            IROpcode.RWLOCK_TRYRDLOCK,
            IROpcode.RWLOCK_TRYWRLOCK,
            IROpcode.RWLOCK_UNLOCK,
            IROpcode.SEM_INIT,
            IROpcode.SEM_WAIT,
            IROpcode.SEM_POST,
            IROpcode.SEM_DESTROY,
            IROpcode.COND_WAIT,
            IROpcode.COND_SIGNAL,
            IROpcode.COND_BROADCAST,
            IROpcode.BARRIER_INIT,
            IROpcode.BARRIER_WAIT,
            IROpcode.ATOMIC_LOAD,
            IROpcode.ATOMIC_STORE,
            IROpcode.ATOMIC_RMW,
            IROpcode.ATOMIC_CAS,
            IROpcode.FENCE,
            IROpcode.ATOMIC_BEGIN,
            IROpcode.ATOMIC_END,
        ):
            return self._step_concurrency(ins, s, ctx)

        if op == IROpcode.NONDET:
            if ins.result is not None:
                rk = val_key(ctx.function.name, ins.result)
                sv = ScalarValue.from_type(ins.result.ir_type)
                return (s.set_scalar(rk, sv, sync_oct=self.config.enable_octagon_domain), diags)
            return (s, diags)

        if op == IROpcode.ASSUME:
            if ins.operands:
                return (self._refine_cond_single(ins.operands[0], True, s, ctx), diags)
            return (s, diags)

        if op == IROpcode.ASSERT:
            return self._step_assert(ins, s, ctx)

        return (s, diags)

    # ------------------------------------------------------------------
    # Evaluation Helpers
    # ------------------------------------------------------------------

    def _eval_scalar(self, val: IRValue, s: SingleAbstractState, ctx: TransferContext) -> ScalarValue:
        if isinstance(val, IRConst):
            if val.is_null:
                return ScalarValue.const(0, bit_width=64, signed=False)
            if isinstance(val.value, bool):
                return ScalarValue.const(1 if val.value else 0, bit_width=1, signed=False)
            if isinstance(val.value, int):
                return ScalarValue.const(val.value, _type_bit_width(val.ir_type), _type_is_signed(val.ir_type))
            return ScalarValue.from_type(val.ir_type)
        if isinstance(val, IRUndef):
            return ScalarValue.from_type(val.ir_type)
        if isinstance(val, IRRegister):
            rk = val_key(ctx.function.name, val)
            if s.scalars.has_key(rk) or s.octagon.has_var(rk):
                sc = s.get_scalar(rk)
                if not sc.is_top():
                    return sc
            return ScalarValue.from_type(val.ir_type)
        return ScalarValue.from_type(val.ir_type)

    def _eval_ptr(self, val: IRValue, s: SingleAbstractState, ctx: TransferContext) -> AbstractPtr:
        if isinstance(val, IRConst):
            if val.is_null or (isinstance(val.value, int) and val.value == 0):
                return AbstractPtr.null()
            return AbstractPtr.top()
        if isinstance(val, IRGlobalRef):
            return AbstractPtr.to_site(f"global:{val.name}", Interval.const(0), nullability=Nullability.NOT_NULL)
        if isinstance(val, IRFunctionRef):
            return AbstractPtr.to_site(f"fn:{val.name}", Interval.const(0), nullability=Nullability.NOT_NULL)
        if isinstance(val, IRRegister):
            rk = val_key(ctx.function.name, val)
            ptr = s.heap.get_ptr(rk)
            if not ptr.is_top():
                return ptr
            # Fallback to prepass Andersen points-to
            pts = ctx.points_to.points_to_reg(ctx.function.name, val)
            if pts:
                tgts = tuple(PtrTarget(loc.loc_id, Interval.top()) for loc in sorted(pts, key=lambda l: l.loc_id))
                return AbstractPtr(tgts, Nullability.MAYBE_NULL)
            return ptr
        return AbstractPtr.top()

    # ------------------------------------------------------------------
    # Arithmetic / Bitwise / Comparison Transformers
    # ------------------------------------------------------------------

    def _step_binary(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        diags: List[Diagnostic] = []
        if len(ins.operands) < 2 or ins.result is None:
            return (s, diags)

        op = ins.opcode
        lhs_v, rhs_v = ins.operands[0], ins.operands[1]
        lhs = self._eval_scalar(lhs_v, s, ctx)
        rhs = self._eval_scalar(rhs_v, s, ctx)
        res_t = ins.result.ir_type
        w = _type_bit_width(res_t)
        signed = _type_is_signed(res_t)
        rk = val_key(ctx.function.name, ins.result)

        # Division / Remainder by zero check
        if op in (IROpcode.SDIV, IROpcode.UDIV, IROpcode.SREM, IROpcode.UREM):
            dz = rhs.interval.div_zero_status(rhs.interval) if False else Interval.const(0).div_zero_status(rhs.interval)
            # Check whether divisor may or must be zero
            if rhs.sign.must_be_zero():
                dz = TernaryTruth.DEFINITELY_TRUE
            elif not rhs.sign.may_be_zero():
                dz = TernaryTruth.DEFINITELY_FALSE
            else:
                dz = TernaryTruth.MAYBE

            if dz == TernaryTruth.DEFINITELY_TRUE:
                diags.append(
                    self._make_diag(
                        BugCategory.DIVISION_BY_ZERO,
                        BugSeverity.CRITICAL,
                        Confidence.HIGH,
                        f"Definite division/modulo by zero in {ctx.function.name}",
                        ctx.function.name,
                        ins.span,
                    )
                )
                return (SingleAbstractState.bottom(), diags)
            if dz == TernaryTruth.MAYBE:
                diags.append(
                    self._make_diag(
                        BugCategory.DIVISION_BY_ZERO,
                        BugSeverity.HIGH,
                        Confidence.MEDIUM,
                        f"Potential division/modulo by zero (divisor {rhs.interval} may be 0)",
                        ctx.function.name,
                        ins.span,
                    )
                )

        # Evaluate exact mathematical result on StridedInterval, Bitmask, Sign
        res_oct = s.octagon
        if op == IROpcode.ADD:
            raw_st = lhs.strided.add(rhs.strided)
            raw_bm = lhs.bitmask.add(rhs.bitmask)
            raw_sg = lhs.sign.add(rhs.sign)
            if self.config.enable_octagon_domain:
                res_oct = self._oct_binary_add(res_oct, rk, lhs_v, rhs_v, lhs.interval, rhs.interval, ctx)
        elif op == IROpcode.SUB:
            raw_st = lhs.strided.sub(rhs.strided)
            raw_bm = lhs.bitmask.sub(rhs.bitmask)
            raw_sg = lhs.sign.sub(rhs.sign)
            if self.config.enable_octagon_domain:
                res_oct = self._oct_binary_sub(res_oct, rk, lhs_v, rhs_v, lhs.interval, rhs.interval, ctx)
        elif op == IROpcode.MUL:
            raw_st = lhs.strided.mul(rhs.strided)
            raw_bm = lhs.bitmask.mul(rhs.bitmask)
            raw_sg = lhs.sign.mul(rhs.sign)
        elif op == IROpcode.SDIV:
            raw_st = lhs.strided.sdiv(rhs.strided)
            raw_bm = BitmaskDomain.top(w)
            raw_sg = lhs.sign.sdiv(rhs.sign)
        elif op == IROpcode.UDIV:
            raw_st = lhs.strided.udiv(rhs.strided, bit_width=w)
            raw_bm = BitmaskDomain.top(w)
            raw_sg = SignDomain.non_neg()
        elif op == IROpcode.SREM:
            raw_st = lhs.strided.srem(rhs.strided)
            raw_bm = BitmaskDomain.top(w)
            raw_sg = SignDomain.from_interval(raw_st.interval)
        elif op == IROpcode.UREM:
            raw_st = lhs.strided.urem(rhs.strided, bit_width=w)
            raw_bm = BitmaskDomain.top(w)
            raw_sg = SignDomain.non_neg()
        elif op == IROpcode.AND:
            raw_st = lhs.strided.band(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.band(rhs.bitmask)
            raw_sg = SignDomain.from_interval(raw_st.interval)
        elif op == IROpcode.OR:
            raw_st = lhs.strided.bor(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.bor(rhs.bitmask)
            raw_sg = SignDomain.from_interval(raw_st.interval)
        elif op == IROpcode.XOR:
            raw_st = lhs.strided.bxor(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.bxor(rhs.bitmask)
            raw_sg = SignDomain.from_interval(raw_st.interval)
        elif op == IROpcode.SHL:
            raw_st = lhs.strided.shl(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.shl(rhs.interval)
            raw_sg = SignDomain.from_interval(raw_st.interval)
        elif op == IROpcode.LSHR:
            raw_st = lhs.strided.lshr(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.lshr(rhs.interval)
            raw_sg = SignDomain.non_neg()
        else:  # ASHR
            raw_st = lhs.strided.ashr(rhs.strided, bit_width=w)
            raw_bm = lhs.bitmask.ashr(rhs.interval)
            raw_sg = SignDomain.from_interval(raw_st.interval)

        # Signed overflow check (on ADD/SUB/MUL/SDIV with bounded non-trivial operands)
        if signed and isinstance(res_t, IntType) and op in (IROpcode.ADD, IROpcode.SUB, IROpcode.MUL, IROpcode.SDIV):
            self._check_signed_overflow(
                raw_st.interval, res_t, lhs, rhs, op, ins, ctx, diags
            )

        # Wrap to target IR type
        wrapped_st = raw_st.wrap(w, signed)
        if wrapped_st != raw_st:
            # Two's-complement wraparound breaks exact linear equality in Octagon
            res_oct = s.octagon.assign_interval(rk, wrapped_st.interval)
            wrapped_sg = SignDomain.from_interval(wrapped_st.interval)
        else:
            wrapped_sg = raw_sg
            if res_oct.has_var(rk):
                oct_iv = res_oct.extract_interval(rk)
                wrapped_st = wrapped_st.meet(StridedInterval.from_interval(oct_iv))
                wrapped_sg = SignDomain.from_interval(wrapped_st.interval)
            else:
                res_oct = res_oct.assign_interval(rk, wrapped_st.interval)

        res_val = ScalarValue(wrapped_st, raw_bm, wrapped_sg, bit_width=w, signed=signed)
        nxt = SingleAbstractState(s.scalars.set(rk, res_val), res_oct, s.heap, s.concurrency)
        return (nxt, diags)

    def _check_signed_overflow(
        self,
        raw_iv: Interval,
        res_t: IntType,
        lhs: ScalarValue,
        rhs: ScalarValue,
        op: IROpcode,
        ins: IRInstruction,
        ctx: TransferContext,
        diags: List[Diagnostic],
    ) -> None:
        if raw_iv.is_bottom():
            return
        ov = raw_iv.check_overflow(res_t)
        if ov == OverflowStatus.NO_OVERFLOW:
            return
        if ov == OverflowStatus.MUST_OVERFLOW:
            diags.append(
                self._make_diag(
                    BugCategory.SIGNED_OVERFLOW,
                    BugSeverity.HIGH,
                    Confidence.HIGH,
                    f"Definite signed {op.value} overflow in '{ctx.function.name}': {raw_iv} outside {res_t.format_c()}",
                    ctx.function.name,
                    ins.span,
                )
            )
            return
        # MAY_OVERFLOW: report only when at least one operand has nontrivial tightened constraints
        # (prevents spamming every unconstrained parameter `a + b` in helper functions)
        full_rng = Interval.from_type(res_t)
        lhs_constrained = lhs.interval != full_rng and not lhs.interval.is_top()
        rhs_constrained = rhs.interval != full_rng and not rhs.interval.is_top()
        if lhs_constrained and rhs_constrained:
            # Avoid false positive when one operand is small const and the other wasn't constrained against overflow
            # unless the interval actually came from explicit non-full-width bounds
            both_nontrivial = (
                lhs.interval.lo > full_rng.lo or lhs.interval.hi < full_rng.hi
            ) and (
                rhs.interval.lo > full_rng.lo or rhs.interval.hi < full_rng.hi
            )
            if both_nontrivial:
                diags.append(
                    self._make_diag(
                        BugCategory.SIGNED_OVERFLOW,
                        BugSeverity.MEDIUM,
                        Confidence.MEDIUM,
                        f"Potential signed {op.value} overflow in '{ctx.function.name}': {raw_iv} exceeds [{res_t.min_value}, {res_t.max_value}]",
                        ctx.function.name,
                        ins.span,
                    )
                )

    def _oct_binary_add(
        self,
        oct_d: OctagonDomain,
        rk: str,
        lhs_v: IRValue,
        rhs_v: IRValue,
        lhs_iv: Interval,
        rhs_iv: Interval,
        ctx: TransferContext,
    ) -> OctagonDomain:
        if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRConst) and isinstance(rhs_v.value, int):
            return oct_d.assign_var_plus_const(rk, val_key(ctx.function.name, lhs_v), int(rhs_v.value))
        if isinstance(rhs_v, IRRegister) and isinstance(lhs_v, IRConst) and isinstance(lhs_v.value, int):
            return oct_d.assign_var_plus_const(rk, val_key(ctx.function.name, rhs_v), int(lhs_v.value))
        if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRRegister):
            return oct_d.assign_add_vars(
                rk,
                val_key(ctx.function.name, lhs_v),
                val_key(ctx.function.name, rhs_v),
                y_iv=lhs_iv,
                z_iv=rhs_iv,
            )
        return oct_d.assign_interval(rk, lhs_iv.add(rhs_iv))

    def _oct_binary_sub(
        self,
        oct_d: OctagonDomain,
        rk: str,
        lhs_v: IRValue,
        rhs_v: IRValue,
        lhs_iv: Interval,
        rhs_iv: Interval,
        ctx: TransferContext,
    ) -> OctagonDomain:
        if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRConst) and isinstance(rhs_v.value, int):
            return oct_d.assign_var_plus_const(rk, val_key(ctx.function.name, lhs_v), -int(rhs_v.value))
        if isinstance(rhs_v, IRRegister) and isinstance(lhs_v, IRConst) and isinstance(lhs_v.value, int):
            return oct_d.assign_neg_var_plus_const(rk, val_key(ctx.function.name, rhs_v), int(lhs_v.value))
        if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRRegister):
            return oct_d.assign_sub_vars(
                rk,
                val_key(ctx.function.name, lhs_v),
                val_key(ctx.function.name, rhs_v),
                y_iv=lhs_iv,
                z_iv=rhs_iv,
            )
        return oct_d.assign_interval(rk, lhs_iv.sub(rhs_iv))

    def _step_unary(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        diags: List[Diagnostic] = []
        if not ins.operands or ins.result is None:
            return (s, diags)
        op = ins.opcode
        op_v = ins.operands[0]
        src = self._eval_scalar(op_v, s, ctx)
        res_t = ins.result.ir_type
        w = _type_bit_width(res_t)
        signed = _type_is_signed(res_t)
        rk = val_key(ctx.function.name, ins.result)

        oct_d = s.octagon
        if op == IROpcode.NEG:
            raw_st = src.strided.neg()
            if signed and isinstance(res_t, IntType):
                self._check_signed_overflow(raw_st.interval, res_t, src, ScalarValue.const(-1), op, ins, ctx, diags)
            res_st = raw_st.wrap(w, signed)
            res_bm = src.bitmask.neg()
            res_sg = src.sign.neg()
            if self.config.enable_octagon_domain and isinstance(op_v, IRRegister):
                oct_d = oct_d.assign_neg_var_plus_const(rk, val_key(ctx.function.name, op_v), 0)
        elif op == IROpcode.NOT:
            res_st = src.strided.bnot().wrap(w, signed)
            res_bm = src.bitmask.bnot()
            res_sg = SignDomain.from_interval(res_st.interval)
        else:  # LNOT
            # Handle pointer logical not (!ptr)
            if isinstance(op_v.ir_type, PointerType):
                ptr = self._eval_ptr(op_v, s, ctx)
                if ptr.nullability == Nullability.NULL:
                    b_iv = Interval.const(1)
                elif ptr.nullability == Nullability.NOT_NULL:
                    b_iv = Interval.const(0)
                else:
                    b_iv = Interval(0, 1)
                res_st = StridedInterval.from_interval(b_iv)
                res_bm = BitmaskDomain.from_type(res_t)
                res_sg = SignDomain.from_interval(b_iv)
            else:
                b_iv = src.interval.lnot()
                res_st = StridedInterval.from_interval(b_iv)
                res_bm = BitmaskDomain.from_type(res_t)
                res_sg = SignDomain.from_interval(b_iv)

        res_val = ScalarValue(res_st, res_bm, res_sg, bit_width=w, signed=signed)
        if not oct_d.has_var(rk) and self.config.enable_octagon_domain:
            oct_d = oct_d.assign_interval(rk, res_val.interval)
        return (SingleAbstractState(s.scalars.set(rk, res_val), oct_d, s.heap, s.concurrency), diags)

    def _step_cmp(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if len(ins.operands) < 2 or ins.result is None:
            return (s, [])
        lhs_v, rhs_v = ins.operands[0], ins.operands[1]
        op = ins.opcode
        rk = val_key(ctx.function.name, ins.result)

        # Pointer comparison against NULL or pointer targets
        if isinstance(lhs_v.ir_type, PointerType) or isinstance(rhs_v.ir_type, PointerType):
            pl = self._eval_ptr(lhs_v, s, ctx)
            pr = self._eval_ptr(rhs_v, s, ctx)
            b_iv = self._eval_ptr_cmp(op, pl, pr)
            res = ScalarValue.from_interval(b_iv, _type_bit_width(ins.result.ir_type), _type_is_signed(ins.result.ir_type))
            return (s.set_scalar(rk, res, sync_oct=False), [])

        lhs = self._eval_scalar(lhs_v, s, ctx)
        rhs = self._eval_scalar(rhs_v, s, ctx)
        w = max(lhs.bit_width, rhs.bit_width)
        cmp_st = lhs.strided.eval_cmp(op, rhs.strided, bit_width=w)
        # Also consult octagon relational diff
        if not cmp_st.is_singleton() and self.config.enable_octagon_domain:
            if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRRegister):
                oct_cmp = s.octagon.eval_cmp(
                    op, val_key(ctx.function.name, lhs_v), val_key(ctx.function.name, rhs_v)
                )
                cmp_st = cmp_st.meet(StridedInterval.from_interval(oct_cmp))
        res = ScalarValue.from_interval(
            cmp_st.interval, _type_bit_width(ins.result.ir_type), _type_is_signed(ins.result.ir_type)
        )
        return (s.set_scalar(rk, res, sync_oct=False), [])

    @staticmethod
    def _eval_ptr_cmp(op: IROpcode, pl: AbstractPtr, pr: AbstractPtr) -> Interval:
        if op == IROpcode.CMP_EQ:
            if pl.nullability == Nullability.NULL and pr.nullability == Nullability.NULL:
                return Interval.boolean(True)
            if (pl.nullability == Nullability.NULL and pr.nullability == Nullability.NOT_NULL) or (
                pr.nullability == Nullability.NULL and pl.nullability == Nullability.NOT_NULL
            ):
                return Interval.boolean(False)
            return Interval.boolean(None)
        if op == IROpcode.CMP_NE:
            eq = AbstractTransformer._eval_ptr_cmp(IROpcode.CMP_EQ, pl, pr)
            return eq.lnot()
        return Interval.boolean(None)

    def _step_copy_or_cast(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if not ins.operands or ins.result is None:
            return (s, [])
        src_v = ins.operands[0]
        rk = val_key(ctx.function.name, ins.result)
        dst_t = ins.result.ir_type

        if isinstance(dst_t, PointerType) or isinstance(src_v.ir_type, PointerType):
            ptr = self._eval_ptr(src_v, s, ctx)
            nxt_heap = s.heap.set_ptr(rk, ptr) if not ptr.is_top() else s.heap
            if isinstance(dst_t, PointerType):
                return (SingleAbstractState(s.scalars, s.octagon, nxt_heap, s.concurrency), [])

        src_sc = self._eval_scalar(src_v, s, ctx)
        w = _type_bit_width(dst_t)
        signed = _type_is_signed(dst_t)
        if ins.opcode == IROpcode.COPY:
            res_sc = src_sc
            oct_d = s.octagon
            if self.config.enable_octagon_domain and isinstance(src_v, IRRegister):
                oct_d = oct_d.assign_var_plus_const(rk, val_key(ctx.function.name, src_v), 0)
            return (SingleAbstractState(s.scalars.set(rk, res_sc), oct_d, s.heap, s.concurrency), [])

        # CAST: widen using source signedness (zext for bool/unsigned, sext for signed)
        src_signed = _type_is_signed(src_v.ir_type)
        casted_st = src_sc.strided.cast(src_v.ir_type, dst_t)
        if w > src_sc.bit_width:
            casted_bm = src_sc.bitmask.sext(w) if src_signed else src_sc.bitmask.zext(w)
        else:
            casted_bm = src_sc.bitmask.trunc(w)
        res_sc = ScalarValue(
            casted_st, casted_bm, SignDomain.from_interval(casted_st.interval), bit_width=w, signed=signed
        )
        oct_d = s.octagon
        if (
            self.config.enable_octagon_domain
            and isinstance(src_v, IRRegister)
            and casted_st.interval == src_sc.interval
        ):
            oct_d = oct_d.assign_var_plus_const(rk, val_key(ctx.function.name, src_v), 0)
        elif self.config.enable_octagon_domain:
            oct_d = oct_d.assign_interval(rk, res_sc.interval)
        return (SingleAbstractState(s.scalars.set(rk, res_sc), oct_d, s.heap, s.concurrency), [])

    def _step_select(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if len(ins.operands) < 3 or ins.result is None:
            return (s, [])
        cond_v, t_v, f_v = ins.operands[0], ins.operands[1], ins.operands[2]
        rk = val_key(ctx.function.name, ins.result)

        t_state = self._refine_cond_single(cond_v, True, s, ctx)
        f_state = self._refine_cond_single(cond_v, False, s, ctx)
        res_t = ins.result.ir_type

        t_sc = self._eval_scalar(t_v, t_state, ctx) if not t_state.is_bottom() else ScalarValue.bottom(_type_bit_width(res_t), _type_is_signed(res_t))
        f_sc = self._eval_scalar(f_v, f_state, ctx) if not f_state.is_bottom() else ScalarValue.bottom(_type_bit_width(res_t), _type_is_signed(res_t))
        res_sc = t_sc.join(f_sc)

        nxt = s.set_scalar(rk, res_sc, sync_oct=self.config.enable_octagon_domain)
        if isinstance(res_t, PointerType):
            tp = self._eval_ptr(t_v, t_state, ctx) if not t_state.is_bottom() else AbstractPtr.bottom()
            fp = self._eval_ptr(f_v, f_state, ctx) if not f_state.is_bottom() else AbstractPtr.bottom()
            nxt = SingleAbstractState(nxt.scalars, nxt.octagon, nxt.heap.set_ptr(rk, tp.join(fp)), nxt.concurrency)
        return (nxt, [])

    # ------------------------------------------------------------------
    # Memory & Pointer Transformers
    # ------------------------------------------------------------------

    def _step_alloca(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if ins.result is None:
            return (s, [])
        rk = val_key(ctx.function.name, ins.result)
        site_id = f"stack:{ctx.function.name}.{ins.result.name}"
        sz_bytes = ins.alloc_size_bytes
        if sz_bytes is None and ins.target_type is not None:
            sz_bytes = ins.target_type.size_bytes(self.layout)
        sz_iv = Interval.const(sz_bytes) if sz_bytes is not None else Interval.non_negative()
        # Aggregates or sync objects treated as initialized until field-tracked writes
        init_st = (
            InitState.UNINIT
            if (ins.target_type is not None and ins.target_type.is_scalar())
            else InitState.INIT
        )
        new_heap, hazards = s.heap.allocate(
            site_id,
            rk,
            kind=MemoryRegionKind.STACK_ALLOCA,
            function_name=ctx.function.name,
            size_bytes=sz_iv,
            init_state=init_st,
            span=ins.span,
            may_fail_null=False,
        )
        diags = [self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hazards]
        return (SingleAbstractState(s.scalars, s.octagon, new_heap, s.concurrency), diags)

    def _extract_alloc_count_and_scale(
        self, sz_val: IRValue, ctx: TransferContext
    ) -> Optional[Tuple[str, int]]:
        """Recover ``(count_var, scale)`` if ``sz_val`` was computed as ``count * scale``."""
        if not isinstance(sz_val, IRRegister):
            return None
        def_pair = ctx.def_map.get(sz_val)
        if def_pair is None:
            if isinstance(sz_val.ir_type, IntType):
                return (val_key(ctx.function.name, sz_val), 1)
            return None
        _, def_ins = def_pair
        if def_ins.opcode == IROpcode.CAST and def_ins.operands:
            return self._extract_alloc_count_and_scale(def_ins.operands[0], ctx)
        if def_ins.opcode == IROpcode.MUL and len(def_ins.operands) == 2:
            a, b = def_ins.operands[0], def_ins.operands[1]
            if isinstance(a, IRRegister) and isinstance(b, IRConst) and isinstance(b.value, int) and b.value > 0:
                return (val_key(ctx.function.name, a), int(b.value))
            if isinstance(b, IRRegister) and isinstance(a, IRConst) and isinstance(a.value, int) and a.value > 0:
                return (val_key(ctx.function.name, b), int(a.value))
        return (val_key(ctx.function.name, sz_val), 1)

    def _step_malloc(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if ins.result is None:
            return (s, [])
        diags: List[Diagnostic] = []
        rk = val_key(ctx.function.name, ins.result)
        site_id = f"heap:{ctx.function.name}#{ins.instr_id}"

        sz_val = ins.operands[0] if ins.operands else None
        sz_iv = self._eval_scalar(sz_val, s, ctx).interval if sz_val is not None else Interval.non_negative()
        sz_var = val_key(ctx.function.name, sz_val) if isinstance(sz_val, IRRegister) else None

        # Check negative size passed to size_t malloc or wrapped multiplication overflow
        if sz_val is not None:
            self._check_malloc_size_overflow(sz_val, sz_iv, ins, s, ctx, diags)

        clean_sz = sz_iv.meet(Interval(0, SIZE_MAX_64))
        if clean_sz.is_bottom():
            clean_sz = Interval(0, SIZE_MAX_64)

        new_heap, hazards = s.heap.allocate(
            site_id,
            rk,
            kind=MemoryRegionKind.HEAP_ALLOC,
            function_name=ctx.function.name,
            size_bytes=clean_sz,
            init_state=InitState.UNINIT,
            size_var=sz_var,
            span=ins.span,
            may_fail_null=True,
        )
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hazards)
        return (SingleAbstractState(s.scalars, s.octagon, new_heap, s.concurrency), diags)

    def _check_malloc_size_overflow(
        self,
        sz_val: IRValue,
        sz_iv: Interval,
        ins: IRInstruction,
        s: SingleAbstractState,
        ctx: TransferContext,
        diags: List[Diagnostic],
    ) -> None:
        # 1. Negative signed argument converted to huge size_t
        if isinstance(sz_val, IRRegister):
            def_pair = ctx.def_map.get(sz_val)
            if def_pair is not None and def_pair[1].opcode == IROpcode.CAST and def_pair[1].operands:
                inner = def_pair[1].operands[0]
                if _type_is_signed(inner.ir_type):
                    inner_iv = self._eval_scalar(inner, s, ctx).interval
                    if inner_iv.hi < 0:
                        diags.append(
                            self._make_diag(
                                BugCategory.ALLOC_SIZE_OVERFLOW,
                                BugSeverity.CRITICAL,
                                Confidence.HIGH,
                                f"Negative allocation size {inner_iv} converted to unsigned size_t",
                                ctx.function.name,
                                ins.span,
                            )
                        )
                        return
                # Check if inner expression was MUL that overflowed signed/unsigned type
                inner_pair = ctx.def_map.get(inner) if isinstance(inner, IRRegister) else None
                if inner_pair is not None and inner_pair[1].opcode == IROpcode.MUL and len(inner_pair[1].operands) == 2:
                    m_ins = inner_pair[1]
                    a_iv = self._eval_scalar(m_ins.operands[0], s, ctx).interval
                    b_iv = self._eval_scalar(m_ins.operands[1], s, ctx).interval
                    raw_prod = a_iv.mul(b_iv)
                    if isinstance(inner.ir_type, IntType):
                        ov = raw_prod.check_overflow(inner.ir_type)
                        if ov == OverflowStatus.MUST_OVERFLOW or (
                            ov == OverflowStatus.MAY_OVERFLOW and (a_iv.hi >= (1 << 20) or b_iv.hi >= (1 << 20))
                        ):
                            diags.append(
                                self._make_diag(
                                    BugCategory.ALLOC_SIZE_OVERFLOW,
                                    BugSeverity.CRITICAL,
                                    Confidence.HIGH if ov == OverflowStatus.MUST_OVERFLOW else Confidence.MEDIUM,
                                    f"Integer overflow in malloc size calculation ({a_iv} * {b_iv})",
                                    ctx.function.name,
                                    ins.span,
                                )
                            )
                            return

        if sz_iv.hi > SIZE_MAX_64:
            diags.append(
                self._make_diag(
                    BugCategory.ALLOC_SIZE_OVERFLOW,
                    BugSeverity.CRITICAL,
                    Confidence.HIGH if sz_iv.lo > SIZE_MAX_64 else Confidence.MEDIUM,
                    f"Allocation size {sz_iv} overflows size_t",
                    ctx.function.name,
                    ins.span,
                )
            )

    def _step_calloc(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if ins.result is None:
            return (s, [])
        diags: List[Diagnostic] = []
        rk = val_key(ctx.function.name, ins.result)
        site_id = f"heap:{ctx.function.name}#{ins.instr_id}"

        nmemb_iv = self._eval_scalar(ins.operands[0], s, ctx).interval if len(ins.operands) >= 1 else Interval.non_negative()
        elem_iv = self._eval_scalar(ins.operands[1], s, ctx).interval if len(ins.operands) >= 2 else Interval.non_negative()
        prod = nmemb_iv.mul(elem_iv)

        if nmemb_iv.lo < 0 or elem_iv.lo < 0:
            diags.append(
                self._make_diag(
                    BugCategory.ALLOC_SIZE_OVERFLOW,
                    BugSeverity.HIGH,
                    Confidence.HIGH if (nmemb_iv.hi < 0 or elem_iv.hi < 0) else Confidence.MEDIUM,
                    f"Negative count/size in calloc({nmemb_iv}, {elem_iv})",
                    ctx.function.name,
                    ins.span,
                )
            )
        elif prod.lo > SIZE_MAX_64:
            diags.append(
                self._make_diag(
                    BugCategory.ALLOC_SIZE_OVERFLOW,
                    BugSeverity.CRITICAL,
                    Confidence.HIGH,
                    f"Definite calloc multiplication overflow: {nmemb_iv} * {elem_iv}",
                    ctx.function.name,
                    ins.span,
                )
            )
        elif prod.hi > SIZE_MAX_64 and not is_inf(prod.hi):
            diags.append(
                self._make_diag(
                    BugCategory.ALLOC_SIZE_OVERFLOW,
                    BugSeverity.HIGH,
                    Confidence.MEDIUM,
                    f"Potential calloc multiplication overflow: {nmemb_iv} * {elem_iv} > SIZE_MAX",
                    ctx.function.name,
                    ins.span,
                )
            )

        clean_sz = prod.meet(Interval(0, SIZE_MAX_64))
        if clean_sz.is_bottom():
            clean_sz = Interval(0, SIZE_MAX_64)
        new_heap, hazards = s.heap.allocate(
            site_id,
            rk,
            kind=MemoryRegionKind.HEAP_ALLOC,
            function_name=ctx.function.name,
            size_bytes=clean_sz,
            init_state=InitState.INIT,
            span=ins.span,
            may_fail_null=True,
        )
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hazards)
        return (SingleAbstractState(s.scalars, s.octagon, new_heap, s.concurrency), diags)

    def _step_realloc(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if ins.result is None:
            return (s, [])
        diags: List[Diagnostic] = []
        rk = val_key(ctx.function.name, ins.result)
        old_ptr = self._eval_ptr(ins.operands[0], s, ctx) if ins.operands else AbstractPtr.null()
        sz_val = ins.operands[1] if len(ins.operands) >= 2 else None
        sz_iv = self._eval_scalar(sz_val, s, ctx).interval if sz_val is not None else Interval.non_negative()
        if sz_val is not None:
            self._check_malloc_size_overflow(sz_val, sz_iv, ins, s, ctx, diags)

        # Free old pointer if non-null
        heap_after_free, f_hazards = s.heap.free_ptr(old_ptr, ins.span, is_realloc=True)
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in f_hazards)

        site_id = f"heap:{ctx.function.name}#{ins.instr_id}"
        clean_sz = sz_iv.meet(Interval(0, SIZE_MAX_64))
        if clean_sz.is_bottom():
            clean_sz = Interval(0, SIZE_MAX_64)
        new_heap, a_hazards = heap_after_free.allocate(
            site_id,
            rk,
            kind=MemoryRegionKind.HEAP_ALLOC,
            function_name=ctx.function.name,
            size_bytes=clean_sz,
            init_state=InitState.MAYBE_INIT,
            span=ins.span,
            may_fail_null=True,
        )
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in a_hazards)
        return (SingleAbstractState(s.scalars, s.octagon, new_heap, s.concurrency), diags)

    def _step_free(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if not ins.operands:
            return (s, [])
        ptr = self._eval_ptr(ins.operands[0], s, ctx)
        new_heap, hazards = s.heap.free_ptr(ptr, ins.span)
        diags = [self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hazards]
        return (SingleAbstractState(s.scalars, s.octagon, new_heap, s.concurrency), diags)

    def _step_gep(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if not ins.operands or ins.result is None:
            return (s, [])
        rk = val_key(ctx.function.name, ins.result)
        base_v = ins.operands[0]
        base_ptr = self._eval_ptr(base_v, s, ctx)
        oct_d = s.octagon

        if ins.field_name is not None:
            # Struct / Union field GEP
            byte_off = self._resolve_field_offset(base_v.ir_type, ins.field_name, ins.field_index)
            delta = Interval.const(byte_off)
            new_ptr = base_ptr.with_offset_delta(delta)
            return (SingleAbstractState(s.scalars, oct_d, s.heap.set_ptr(rk, new_ptr), s.concurrency), [])

        # Array / Pointer-arithmetic GEP
        elem_size = 1
        if isinstance(ins.result.ir_type, PointerType):
            elem_size = max(1, ins.result.ir_type.pointee.size_bytes(self.layout))
        elif isinstance(base_v.ir_type, PointerType):
            elem_size = max(1, base_v.ir_type.pointee.size_bytes(self.layout))

        idx_v = ins.operands[1] if len(ins.operands) >= 2 else IRConst(ctx.module.type_registry.i64_t, 0)
        idx_iv = self._eval_scalar(idx_v, s, ctx).interval
        delta = idx_iv.mul(Interval.const(elem_size))

        # Track symbolic offset variable in octagon when elem_size == 1 or index var is scaled cleanly
        off_var: Optional[str] = None
        if self.config.enable_octagon_domain and isinstance(idx_v, IRRegister):
            idx_key = val_key(ctx.function.name, idx_v)
            if elem_size == 1 and base_ptr.targets and all(t.offset == Interval.const(0) for t in base_ptr.targets):
                off_var = idx_key
            elif base_ptr.targets and len(base_ptr.targets) == 1 and base_ptr.targets[0].offset_var:
                base_ov = base_ptr.targets[0].offset_var
                if isinstance(idx_v, IRConst) and isinstance(idx_v.value, int):
                    off_var = f"gep_off_{ins.instr_id}"
                    oct_d = oct_d.assign_var_plus_const(off_var, base_ov, int(idx_v.value) * elem_size)
        elif (
            self.config.enable_octagon_domain
            and isinstance(idx_v, IRConst)
            and isinstance(idx_v.value, int)
            and base_ptr.targets
            and len(base_ptr.targets) == 1
            and base_ptr.targets[0].offset_var
        ):
            off_var = f"gep_off_{ins.instr_id}"
            oct_d = oct_d.assign_var_plus_const(
                off_var, base_ptr.targets[0].offset_var, int(idx_v.value) * elem_size
            )

        new_ptr = base_ptr.with_offset_delta(delta, new_offset_var=off_var)
        return (SingleAbstractState(s.scalars, oct_d, s.heap.set_ptr(rk, new_ptr), s.concurrency), [])

    def _resolve_field_offset(
        self, ptr_type: Type, field_name: str, field_index: Optional[int]
    ) -> int:
        agg = ptr_type.pointee if isinstance(ptr_type, PointerType) else ptr_type
        if isinstance(agg, StructType):
            fld = agg.get_field(field_name)
            if fld is not None:
                if agg._cached_size is None:
                    agg.compute_layout(self.layout)
                    fld = agg.get_field(field_name)
                if fld is not None:
                    return fld.offset_bytes
        if isinstance(agg, UnionType):
            return 0
        if field_index is not None:
            return max(0, field_index) * self.layout.pointer_size
        return 0

    def _step_ptr_diff(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if len(ins.operands) < 2 or ins.result is None:
            return (s, [])
        rk = val_key(ctx.function.name, ins.result)
        p1 = self._eval_ptr(ins.operands[0], s, ctx)
        p2 = self._eval_ptr(ins.operands[1], s, ctx)
        elem_size = 1
        if isinstance(ins.operands[0].ir_type, PointerType):
            elem_size = max(1, ins.operands[0].ir_type.pointee.size_bytes(self.layout))

        diff_iv = Interval.bottom()
        m2 = {t.site_id: t for t in p2.targets}
        for t1 in p1.targets:
            if t1.site_id in m2:
                byte_d = t1.offset.sub(m2[t1.site_id].offset)
                diff_iv = diff_iv.join(byte_d.sdiv(Interval.const(elem_size)))
        if diff_iv.is_bottom():
            diff_iv = Interval.from_type(ins.result.ir_type)
        sv = ScalarValue.from_interval(diff_iv, _type_bit_width(ins.result.ir_type), _type_is_signed(ins.result.ir_type))
        return (s.set_scalar(rk, sv, sync_oct=self.config.enable_octagon_domain), [])

    def _infer_field_key_from_gep(self, ptr_val: IRValue, ctx: TransferContext) -> Optional[str]:
        if isinstance(ptr_val, IRRegister):
            def_pair = ctx.def_map.get(ptr_val)
            if def_pair is not None and def_pair[1].opcode == IROpcode.GEP:
                return def_pair[1].field_name
        return None

    def _check_relational_elem_access(
        self,
        ptr_val: IRValue,
        ptr: AbstractPtr,
        s: SingleAbstractState,
        ctx: TransferContext,
    ) -> bool:
        """Return True if Octagon proves GEP index is within allocation count ``[0, n - 1]``."""
        if not self.config.enable_octagon_domain or not isinstance(ptr_val, IRRegister):
            return False
        def_pair = ctx.def_map.get(ptr_val)
        if def_pair is None or def_pair[1].opcode != IROpcode.GEP:
            return False
        gep_ins = def_pair[1]
        if gep_ins.field_name is not None or len(gep_ins.operands) < 2:
            return False
        idx_v = gep_ins.operands[1]
        if not isinstance(idx_v, IRRegister):
            return False
        idx_k = val_key(ctx.function.name, idx_v)

        elem_sz = 1
        if isinstance(gep_ins.result and gep_ins.result.ir_type, PointerType):
            elem_sz = max(1, gep_ins.result.ir_type.pointee.size_bytes(self.layout))

        base_v = gep_ins.operands[0]
        if not isinstance(base_v, IRRegister):
            return False
        # Verify base points to offset 0 of site allocated with `count * scale`
        for tgt in ptr.targets:
            site = s.heap.get_site(tgt.site_id)
            if site is None or site.size_var is None:
                return False
            # Resolve count_var on alloc site
            sz_reg_name = site.size_var.split(":", 1)[-1]
            alloc_sz_reg = next(
                (r for r in ctx.def_map if r.full_name == sz_reg_name), None
            )
            if alloc_sz_reg is None:
                return False
            cs = self._extract_alloc_count_and_scale(alloc_sz_reg, ctx)
            if cs is None:
                return False
            count_var, scale = cs
            if elem_sz > scale:
                return False
            idx_iv = s.octagon.extract_interval(idx_k)
            diff = s.octagon.extract_diff_interval(idx_k, count_var)
            if not (idx_iv.lo >= 0 and not is_inf(diff.hi) and diff.hi <= -1):
                return False
        return bool(ptr.targets)

    def _step_load(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if not ins.operands or ins.result is None:
            return (s, [])
        ptr_v = ins.operands[0]
        ptr = self._eval_ptr(ptr_v, s, ctx)
        res_t = ins.result.ir_type
        rk = val_key(ctx.function.name, ins.result)
        access_bytes = max(1, res_t.size_bytes(self.layout))
        fkey = self._infer_field_key_from_gep(ptr_v, ctx)

        oct_for_check = s.octagon if self.config.enable_octagon_domain else None
        nxt_heap, hazards = s.heap.check_access(
            ptr, access_bytes, is_write=False, field_key=fkey, octagon=oct_for_check
        )
        if self._check_relational_elem_access(ptr_v, ptr, s, ctx):
            hazards = [h for h in hazards if h.category != BugCategory.BUFFER_OVERFLOW]

        diags = [self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hazards]
        if nxt_heap.is_bottom():
            return (SingleAbstractState.bottom(), diags)

        # Refine pointer non-null after dereference to prevent duplicate cascade warnings
        if ptr.nullability == Nullability.MAYBE_NULL and isinstance(ptr_v, IRRegister):
            nxt_heap = nxt_heap.set_ptr(val_key(ctx.function.name, ptr_v), ptr.refine_null(False))

        loaded = nxt_heap.load_cell(ptr, field_name=fkey)
        # Concurrent threads may modify SHARED_ESCAPED non-stack objects asynchronously;
        # avoid assuming stale pre-spawn values inside thread-entry or multi-threaded code.
        is_shared_escape = any(
            (st := nxt_heap.get_site(sid)) is not None
            and st.kind != MemoryRegionKind.STACK_ALLOCA
            and TypestateFlag.SHARED_ESCAPED in st.ownership.flags
            for sid in ptr.site_ids()
        )
        if is_shared_escape or ctx.function.is_thread_entry:
            loaded = AbstractMemValue(StridedInterval.top(), loaded.pointer)
        if isinstance(res_t, PointerType):
            p_res = loaded.pointer
            if not p_res.is_top():
                nxt_heap = nxt_heap.set_ptr(rk, p_res)
            return (SingleAbstractState(s.scalars, s.octagon, nxt_heap, s.concurrency), diags)

        w = _type_bit_width(res_t)
        signed = _type_is_signed(res_t)
        type_sv = ScalarValue.from_type(res_t)
        loaded_sv = ScalarValue(
            loaded.numeric.meet(type_sv.strided),
            BitmaskDomain.from_type(res_t),
            SignDomain.from_interval(loaded.numeric.interval.meet(type_sv.interval)),
            bit_width=w,
            signed=signed,
        )
        nxt_state = SingleAbstractState(s.scalars, s.octagon, nxt_heap, s.concurrency)
        return (nxt_state.set_scalar(rk, loaded_sv, sync_oct=self.config.enable_octagon_domain), diags)

    def _step_store(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if len(ins.operands) < 2:
            return (s, [])
        val_v, ptr_v = ins.operands[0], ins.operands[1]
        ptr = self._eval_ptr(ptr_v, s, ctx)
        val_t = val_v.ir_type
        access_bytes = max(1, val_t.size_bytes(self.layout))
        fkey = self._infer_field_key_from_gep(ptr_v, ctx)

        oct_for_check = s.octagon if self.config.enable_octagon_domain else None
        heap1, c_hazards = s.heap.check_access(
            ptr, access_bytes, is_write=True, field_key=fkey, octagon=oct_for_check
        )
        if self._check_relational_elem_access(ptr_v, ptr, s, ctx):
            c_hazards = [h for h in c_hazards if h.category != BugCategory.BUFFER_OVERFLOW]

        diags = [self._hazard_to_diag(h, ctx.function.name, ins.span) for h in c_hazards]
        if heap1.is_bottom():
            return (SingleAbstractState.bottom(), diags)

        if ptr.nullability == Nullability.MAYBE_NULL and isinstance(ptr_v, IRRegister):
            heap1 = heap1.set_ptr(val_key(ctx.function.name, ptr_v), ptr.refine_null(False))

        if isinstance(val_t, PointerType):
            mem_val = AbstractMemValue(StridedInterval.top(), self._eval_ptr(val_v, s, ctx))
        else:
            sc = self._eval_scalar(val_v, s, ctx)
            mem_val = AbstractMemValue(sc.strided, AbstractPtr.top())

        heap2, s_hazards = heap1.store_cell(
            ptr, mem_val, field_name=fkey, current_fn=ctx.function.name
        )
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in s_hazards)
        return (SingleAbstractState(s.scalars, s.octagon, heap2, s.concurrency), diags)

    def _step_mem_intrinsic(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        diags: List[Diagnostic] = []
        if len(ins.operands) < 3:
            return (s, diags)
        dst_ptr = self._eval_ptr(ins.operands[0], s, ctx)
        n_iv = self._eval_scalar(ins.operands[2], s, ctx).interval
        access_n = int(n_iv.hi) if not is_inf(n_iv.hi) and n_iv.hi > 0 else 1

        oct_d = s.octagon if self.config.enable_octagon_domain else None
        heap1, h1 = s.heap.check_access(dst_ptr, access_n, is_write=True, octagon=oct_d)
        diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in h1)
        if heap1.is_bottom():
            return (SingleAbstractState.bottom(), diags)

        if ins.opcode in (IROpcode.MEMCPY, IROpcode.MEMMOVE):
            src_ptr = self._eval_ptr(ins.operands[1], s, ctx)
            heap1, h2 = heap1.check_access(src_ptr, access_n, is_write=False, octagon=oct_d)
            diags.extend(self._hazard_to_diag(h, ctx.function.name, ins.span) for h in h2)
            if heap1.is_bottom():
                return (SingleAbstractState.bottom(), diags)

        heap2 = heap1.mark_initialized(dst_ptr)
        if ins.result is not None:
            rk = val_key(ctx.function.name, ins.result)
            heap2 = heap2.set_ptr(rk, dst_ptr)
        return (SingleAbstractState(s.scalars, s.octagon, heap2, s.concurrency), diags)

    # ------------------------------------------------------------------
    # Calls, Verification Intrinsics & Concurrency
    # ------------------------------------------------------------------

    def _step_call(
        self,
        ins: IRInstruction,
        s: SingleAbstractState,
        block_label: str,
        ctx: TransferContext,
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        cname = ins.callee_name or ""
        if cname in ("abort", "exit", "_exit", "__assert_fail"):
            return (SingleAbstractState.bottom(), [])

        if cname in ("strlen", "memcmp") and ins.operands:
            ptr = self._eval_ptr(ins.operands[0], s, ctx)
            nh, hz = s.heap.check_access(ptr, 1, is_write=False, octagon=s.octagon)
            diags = [self._hazard_to_diag(h, ctx.function.name, ins.span) for h in hz]
            if nh.is_bottom():
                return (SingleAbstractState.bottom(), diags)
            if ins.result is not None:
                rk = val_key(ctx.function.name, ins.result)
                iv = Interval.non_negative() if cname == "strlen" else Interval.from_type(ins.result.ir_type)
                sv = ScalarValue.from_interval(iv, _type_bit_width(ins.result.ir_type), _type_is_signed(ins.result.ir_type))
                return (SingleAbstractState(s.scalars, s.octagon, nh, s.concurrency).set_scalar(rk, sv), diags)
            return (SingleAbstractState(s.scalars, s.octagon, nh, s.concurrency), diags)

        if ctx.call_handler is not None:
            return ctx.call_handler(ins, s, block_label)

        # Conservative fallback for external / unknown calls
        cur_heap = s.heap
        for arg in ins.operands:
            if isinstance(arg.ir_type, PointerType):
                ap = self._eval_ptr(arg, s, ctx)
                cur_heap = cur_heap.mark_escaped(ap, TypestateFlag.MOVED)
        nxt = SingleAbstractState(s.scalars, s.octagon, cur_heap, s.concurrency)
        if ins.result is not None:
            rk = val_key(ctx.function.name, ins.result)
            if isinstance(ins.result.ir_type, PointerType):
                nxt = SingleAbstractState(nxt.scalars, nxt.octagon, nxt.heap.set_ptr(rk, AbstractPtr.top()), nxt.concurrency)
            else:
                nxt = nxt.set_scalar(rk, ScalarValue.from_type(ins.result.ir_type), sync_oct=self.config.enable_octagon_domain)
        return (nxt, [])

    def _step_concurrency(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        op = ins.opcode
        diags: List[Diagnostic] = []
        cc = s.concurrency
        hp = s.heap
        sc_env = s.scalars

        def lock_ids_from(op_val: IRValue) -> List[str]:
            ptr = self._eval_ptr(op_val, s, ctx)
            if ptr.targets:
                out_ids: List[str] = []
                for t in ptr.targets:
                    if t.offset.is_singleton() and t.offset.lo != 0:
                        out_ids.append(f"{t.site_id}@{t.offset.lo}")
                    else:
                        out_ids.append(t.site_id)
                return out_ids
            if isinstance(op_val, IRRegister):
                return [f"lock:{val_key(ctx.function.name, op_val)}"]
            return [f"lock:{op_val.format_ir()}"]

        if op == IROpcode.THREAD_SPAWN and len(ins.operands) >= 4:
            th_ptr = self._eval_ptr(ins.operands[0], s, ctx)
            tid = next(iter(th_ptr.site_ids()), f"thread#{ins.instr_id}")
            entry_fn = ins.callee_name
            if not entry_fn and isinstance(ins.operands[2], IRFunctionRef):
                entry_fn = ins.operands[2].name
            arg_ptr = self._eval_ptr(ins.operands[3], s, ctx)
            arg_sites = arg_ptr.site_ids()
            hp = hp.mark_escaped(arg_ptr, TypestateFlag.SHARED_ESCAPED)
            cc = cc.spawn_thread(tid, entry_fn, arg_sites, ins.span)
            if entry_fn:
                ctx.spawn_events.append((entry_fn, SingleAbstractState(sc_env, s.octagon, hp, cc), arg_ptr))
            if ins.result is not None:
                rk = val_key(ctx.function.name, ins.result)
                sc_env = sc_env.set(rk, ScalarValue.const(0, 32, True))
        elif op == IROpcode.THREAD_JOIN and ins.operands:
            th_ptr = self._eval_ptr(ins.operands[0], s, ctx)
            tids = list(th_ptr.site_ids()) or [f"thread:{ins.operands[0].format_ir()}"]
            cc = cc.join_thread(tids)
            if ins.result is not None:
                sc_env = sc_env.set(val_key(ctx.function.name, ins.result), ScalarValue.const(0, 32, True))
        elif op == IROpcode.THREAD_DETACH and ins.operands:
            th_ptr = self._eval_ptr(ins.operands[0], s, ctx)
            tids = list(th_ptr.site_ids()) or [f"thread:{ins.operands[0].format_ir()}"]
            cc = cc.detach_thread(tids)
        elif op in (IROpcode.MUTEX_LOCK, IROpcode.RWLOCK_WRLOCK) and ins.operands:
            lids = lock_ids_from(ins.operands[0])
            lkind = LockKind.RWLOCK if op == IROpcode.RWLOCK_WRLOCK else LockKind.MUTEX
            for lid in lids:
                if cc.lockset.must_hold(lid):
                    hold = cc.lockset.must_held[lid]
                    if hold.lock_kind == LockKind.RWLOCK and hold.mode == LockMode.SHARED:
                        diags.append(
                            self._make_diag(
                                BugCategory.RWLOCK_UPGRADE_DEADLOCK,
                                BugSeverity.CRITICAL,
                                Confidence.HIGH,
                                f"RWLock upgrade deadlock on '{lid}' (write-lock while holding read-lock)",
                                ctx.function.name,
                                ins.span,
                            )
                        )
                    elif hold.lock_kind != LockKind.RECURSIVE_MUTEX:
                        diags.append(
                            self._make_diag(
                                BugCategory.SELF_DEADLOCK,
                                BugSeverity.CRITICAL,
                                Confidence.HIGH,
                                f"Self-deadlock re-acquiring held non-recursive lock '{lid}'",
                                ctx.function.name,
                                ins.span,
                            )
                        )
            cc = ConcurrencyDomain(
                cc.lockset.acquire(lids, LockMode.EXCLUSIVE, lkind, ins.span),
                cc.escapes,
                cc.threads,
                cc.atomics,
            )
            if ins.result is not None:
                sc_env = sc_env.set(val_key(ctx.function.name, ins.result), ScalarValue.const(0, 32, True))
        elif op == IROpcode.RWLOCK_RDLOCK and ins.operands:
            lids = lock_ids_from(ins.operands[0])
            cc = ConcurrencyDomain(
                cc.lockset.acquire(lids, LockMode.SHARED, LockKind.RWLOCK, ins.span),
                cc.escapes,
                cc.threads,
                cc.atomics,
            )
            if ins.result is not None:
                sc_env = sc_env.set(val_key(ctx.function.name, ins.result), ScalarValue.const(0, 32, True))
        elif op in (IROpcode.MUTEX_TRYLOCK, IROpcode.RWLOCK_TRYRDLOCK, IROpcode.RWLOCK_TRYWRLOCK) and ins.operands:
            if ins.result is not None:
                sc_env = sc_env.set(val_key(ctx.function.name, ins.result), ScalarValue.from_type(ins.result.ir_type))
        elif op in (IROpcode.MUTEX_UNLOCK, IROpcode.RWLOCK_UNLOCK) and ins.operands:
            lids = lock_ids_from(ins.operands[0])
            new_ls, missing = cc.lockset.release(lids)
            if missing and not ctx.function.is_declaration:
                diags.append(
                    self._make_diag(
                        BugCategory.UNLOCK_WITHOUT_LOCK,
                        BugSeverity.HIGH,
                        Confidence.MEDIUM,
                        f"Unlocking lock '{lids[0]}' not held along current execution path",
                        ctx.function.name,
                        ins.span,
                    )
                )
            cc = ConcurrencyDomain(new_ls, cc.escapes, cc.threads, cc.atomics)
            if ins.result is not None:
                sc_env = sc_env.set(val_key(ctx.function.name, ins.result), ScalarValue.const(0, 32, True))
        elif op == IROpcode.MUTEX_DESTROY and ins.operands:
            lids = lock_ids_from(ins.operands[0])
            for lid in lids:
                if cc.lockset.may_hold(lid):
                    diags.append(
                        self._make_diag(
                            BugCategory.LOCK_DESTROY_WHILE_HELD,
                            BugSeverity.HIGH,
                            Confidence.HIGH if cc.lockset.must_hold(lid) else Confidence.MEDIUM,
                            f"Destroying lock '{lid}' while held",
                            ctx.function.name,
                            ins.span,
                        )
                    )
        elif op == IROpcode.ATOMIC_BEGIN:
            cc = ConcurrencyDomain(cc.lockset.enter_atomic(), cc.escapes, cc.threads, cc.atomics)
        elif op == IROpcode.ATOMIC_END:
            cc = ConcurrencyDomain(cc.lockset.exit_atomic(), cc.escapes, cc.threads, cc.atomics)
        elif op == IROpcode.FENCE:
            cc = cc.apply_fence(ins.memory_order)
        elif op in (IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS) and ins.operands:
            key = ins.operands[0].format_ir()
            cc = cc.publish_atomic(key, ins.memory_order)
            if ins.result is not None:
                sc_env = sc_env.set(
                    val_key(ctx.function.name, ins.result), ScalarValue.from_type(ins.result.ir_type)
                )
        elif op == IROpcode.ATOMIC_LOAD and ins.operands:
            if ins.result is not None:
                sc_env = sc_env.set(
                    val_key(ctx.function.name, ins.result), ScalarValue.from_type(ins.result.ir_type)
                )
        elif ins.result is not None:
            sc_env = sc_env.set(
                val_key(ctx.function.name, ins.result), ScalarValue.from_type(ins.result.ir_type)
            )

        return (SingleAbstractState(sc_env, s.octagon, hp, cc), diags)

    def _step_assert(
        self, ins: IRInstruction, s: SingleAbstractState, ctx: TransferContext
    ) -> Tuple[SingleAbstractState, List[Diagnostic]]:
        if not ins.operands:
            return (s, [])
        cond_v = ins.operands[0]
        true_s = self._refine_cond_single(cond_v, True, s, ctx)
        false_s = self._refine_cond_single(cond_v, False, s, ctx)
        diags: List[Diagnostic] = []

        if true_s.is_bottom():
            diags.append(
                self._make_diag(
                    BugCategory.ASSERTION_FAILURE,
                    BugSeverity.CRITICAL,
                    Confidence.HIGH,
                    f"Assertion definitely fails in '{ctx.function.name}'",
                    ctx.function.name,
                    ins.span,
                )
            )
            return (SingleAbstractState.bottom(), diags)

        if not false_s.is_bottom():
            diags.append(
                self._make_diag(
                    BugCategory.ASSERTION_FAILURE,
                    BugSeverity.HIGH,
                    Confidence.MEDIUM,
                    f"Assertion may fail in '{ctx.function.name}'",
                    ctx.function.name,
                    ins.span,
                )
            )
        return (true_s, diags)

    # ------------------------------------------------------------------
    # Condition Refinement (Branch Splitting / Assume / Assert)
    # ------------------------------------------------------------------

    def _refine_cond_single(
        self,
        cond_val: IRValue,
        truth: bool,
        s: SingleAbstractState,
        ctx: TransferContext,
        depth: int = 0,
    ) -> SingleAbstractState:
        if s.is_bottom() or depth > 6:
            return s
        if isinstance(cond_val, IRConst):
            c_truth = bool(cond_val.value) and (not cond_val.is_null)
            return s if c_truth == truth else SingleAbstractState.bottom()

        if not isinstance(cond_val, IRRegister):
            return s

        rk = val_key(ctx.function.name, cond_val)
        sc = s.get_scalar(rk)
        target_b = Interval.boolean(truth)
        if sc.interval.meet(target_b).is_bottom():
            return SingleAbstractState.bottom()

        cur = s.set_scalar(
            rk,
            ScalarValue.from_interval(target_b, _type_bit_width(cond_val.ir_type), _type_is_signed(cond_val.ir_type)),
            sync_oct=False,
        )

        def_pair = ctx.def_map.get(cond_val)
        if def_pair is None:
            return cur
        _, def_ins = def_pair
        dop = def_ins.opcode

        if dop == IROpcode.LNOT and def_ins.operands:
            return self._refine_cond_single(def_ins.operands[0], not truth, cur, ctx, depth + 1)

        if dop in (IROpcode.CAST, IROpcode.COPY) and def_ins.operands:
            inner = def_ins.operands[0]
            if isinstance(inner.ir_type, PointerType):
                return self._refine_ptr_null(inner, is_null=(not truth), s=cur, ctx=ctx)
            return self._refine_cond_single(inner, truth, cur, ctx, depth + 1)

        if dop in (
            IROpcode.CMP_EQ,
            IROpcode.CMP_NE,
            IROpcode.CMP_SLT,
            IROpcode.CMP_SLE,
            IROpcode.CMP_SGT,
            IROpcode.CMP_SGE,
            IROpcode.CMP_ULT,
            IROpcode.CMP_ULE,
            IROpcode.CMP_UGT,
            IROpcode.CMP_UGE,
        ) and len(def_ins.operands) >= 2:
            return self._refine_cmp_pair(dop, def_ins.operands[0], def_ins.operands[1], truth, cur, ctx, depth + 1)

        if dop == IROpcode.PHI:
            # Handle short-circuit boolean PHI or conditional flag PHI
            surviving: List[SingleAbstractState] = []
            for pred_lbl, inc_val in def_ins.phi_incoming:
                if isinstance(inc_val, IRConst):
                    inc_b = bool(inc_val.value) and not inc_val.is_null
                    if inc_b == truth:
                        # Refine along predecessor's terminator if it branched into this merge
                        b_refined = self._refine_pred_branch_for_phi(pred_lbl, def_pair[0], cur, ctx, depth + 1)
                        if not b_refined.is_bottom():
                            surviving.append(b_refined)
                else:
                    sub = self._refine_cond_single(inc_val, truth, cur, ctx, depth + 1)
                    if not sub.is_bottom():
                        surviving.append(sub)
            if surviving:
                acc = surviving[0]
                for st in surviving[1:]:
                    acc = acc.join(st)
                return acc
            return SingleAbstractState.bottom()

        return cur

    def _refine_pred_branch_for_phi(
        self,
        pred_lbl: str,
        merge_lbl: str,
        s: SingleAbstractState,
        ctx: TransferContext,
        depth: int,
    ) -> SingleAbstractState:
        blk = ctx.function.get_block(pred_lbl)
        if blk is None or blk.terminator is None:
            return s
        term = blk.terminator
        if term.opcode == IROpcode.COND_BR and term.operands and len(term.targets) >= 2:
            if term.targets[0] == merge_lbl and term.targets[1] != merge_lbl:
                return self._refine_cond_single(term.operands[0], True, s, ctx, depth)
            if term.targets[1] == merge_lbl and term.targets[0] != merge_lbl:
                return self._refine_cond_single(term.operands[0], False, s, ctx, depth)
        return s

    def _refine_ptr_null(
        self, val: IRValue, is_null: bool, s: SingleAbstractState, ctx: TransferContext
    ) -> SingleAbstractState:
        if isinstance(val, IRConst):
            v_is_null = val.is_null or val.value == 0
            return s if v_is_null == is_null else SingleAbstractState.bottom()
        if not isinstance(val, IRRegister):
            return s
        rk = val_key(ctx.function.name, val)
        ptr = self._eval_ptr(val, s, ctx)
        refined_ptr = ptr.refine_null(is_null=is_null)
        if refined_ptr.is_bottom():
            return SingleAbstractState.bottom()

        nxt_heap = s.heap.set_ptr(rk, refined_ptr)
        # If ptr was loaded from a singleton heap cell (e.g. `if (n->data == NULL)`), refine cell too
        def_pair = ctx.def_map.get(val)
        if def_pair is not None and def_pair[1].opcode == IROpcode.LOAD and def_pair[1].operands:
            addr_v = def_pair[1].operands[0]
            addr_ptr = self._eval_ptr(addr_v, s, ctx)
            if len(addr_ptr.targets) == 1:
                tgt = addr_ptr.targets[0]
                site = nxt_heap.get_site(tgt.site_id)
                if site is not None and site.cardinality == Cardinality.ONE:
                    fkey = self._infer_field_key_from_gep(addr_v, ctx)
                    ck = (tgt.site_id, nxt_heap._cell_key_for_offset(tgt.offset, fkey))
                    if ck in nxt_heap._cells:
                        old_cell = nxt_heap._cells[ck]
                        nxt_cells = dict(nxt_heap._cells)
                        nxt_cells[ck] = AbstractMemValue(old_cell.numeric, refined_ptr)
                        nxt_heap = HeapDomain(nxt_heap._sites, nxt_heap._ptrs, nxt_cells)

        # If malloc OOM branch assumed ptr == NULL, eliminate unallocated OOM site so it doesn't leak
        if is_null and ptr.from_alloc_oom and len(ptr.targets) == 1:
            sid = ptr.targets[0].site_id
            sites = nxt_heap.sites
            if sid in sites and sites[sid].cardinality == Cardinality.ONE:
                del sites[sid]
                nxt_heap = HeapDomain(sites, nxt_heap.ptrs, nxt_heap.cells)
        return SingleAbstractState(s.scalars, s.octagon, nxt_heap, s.concurrency)

    def _refine_cmp_pair(
        self,
        op: IROpcode,
        lhs_v: IRValue,
        rhs_v: IRValue,
        truth: bool,
        s: SingleAbstractState,
        ctx: TransferContext,
        depth: int,
    ) -> SingleAbstractState:
        eff_op = op if truth else Interval.negate_cmp_op(op)

        # 1. Pointer comparisons
        if isinstance(lhs_v.ir_type, PointerType) or isinstance(rhs_v.ir_type, PointerType):
            pl = self._eval_ptr(lhs_v, s, ctx)
            pr = self._eval_ptr(rhs_v, s, ctx)
            if eff_op in (IROpcode.CMP_EQ, IROpcode.CMP_NE):
                is_eq = eff_op == IROpcode.CMP_EQ
                if pr.nullability == Nullability.NULL:
                    return self._refine_ptr_null(lhs_v, is_null=is_eq, s=s, ctx=ctx)
                if pl.nullability == Nullability.NULL:
                    return self._refine_ptr_null(rhs_v, is_null=is_eq, s=s, ctx=ctx)
                if is_eq and isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRRegister):
                    met = pl.meet(pr)
                    if met.is_bottom():
                        return SingleAbstractState.bottom()
                    h = s.heap.set_ptr(val_key(ctx.function.name, lhs_v), met).set_ptr(
                        val_key(ctx.function.name, rhs_v), met
                    )
                    return SingleAbstractState(s.scalars, s.octagon, h, s.concurrency)
            return s

        # 2. Numeric Scalar + Octagon refinement
        lhs_sc = self._eval_scalar(lhs_v, s, ctx)
        rhs_sc = self._eval_scalar(rhs_v, s, ctx)
        nl_st, nr_st = StridedInterval.refine_cmp(eff_op, lhs_sc.strided, rhs_sc.strided, truth=True)
        if nl_st.is_bottom() or nr_st.is_bottom():
            return SingleAbstractState.bottom()

        cur = s
        if isinstance(lhs_v, IRRegister):
            lk = val_key(ctx.function.name, lhs_v)
            nl_sc = ScalarValue(nl_st, lhs_sc.bitmask, lhs_sc.sign, lhs_sc.bit_width, lhs_sc.signed)
            if nl_sc.is_bottom():
                return SingleAbstractState.bottom()
            cur = cur.set_scalar(lk, nl_sc, sync_oct=self.config.enable_octagon_domain)
        if isinstance(rhs_v, IRRegister):
            rk_v = val_key(ctx.function.name, rhs_v)
            nr_sc = ScalarValue(nr_st, rhs_sc.bitmask, rhs_sc.sign, rhs_sc.bit_width, rhs_sc.signed)
            if nr_sc.is_bottom():
                return SingleAbstractState.bottom()
            cur = cur.set_scalar(rk_v, nr_sc, sync_oct=self.config.enable_octagon_domain)

        # 2.5 Propagate boolean truthiness back through `reg != 0` / `reg == 0`
        if eff_op in (IROpcode.CMP_EQ, IROpcode.CMP_NE):
            is_neq = eff_op == IROpcode.CMP_NE
            if isinstance(rhs_v, IRConst) and isinstance(rhs_v.value, (int, bool)) and int(rhs_v.value) == 0 and isinstance(lhs_v, IRRegister):
                return self._maybe_refine_bool_source(lhs_v, is_neq, cur, ctx, depth)
            if isinstance(lhs_v, IRConst) and isinstance(lhs_v.value, (int, bool)) and int(lhs_v.value) == 0 and isinstance(rhs_v, IRRegister):
                return self._maybe_refine_bool_source(rhs_v, is_neq, cur, ctx, depth)

        # 3. Relational octagon refinement
        if self.config.enable_octagon_domain:
            oct_d = cur.octagon
            if isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRRegister):
                oct_d = oct_d.assume_cmp_vars(
                    eff_op, val_key(ctx.function.name, lhs_v), val_key(ctx.function.name, rhs_v), offset=0, truth=True
                )
            elif isinstance(lhs_v, IRRegister) and isinstance(rhs_v, IRConst) and isinstance(rhs_v.value, int):
                oct_d = oct_d.assume_cmp_const(eff_op, val_key(ctx.function.name, lhs_v), int(rhs_v.value), truth=True)
            elif isinstance(rhs_v, IRRegister) and isinstance(lhs_v, IRConst) and isinstance(lhs_v.value, int):
                swapped = {
                    IROpcode.CMP_EQ: IROpcode.CMP_EQ,
                    IROpcode.CMP_NE: IROpcode.CMP_NE,
                    IROpcode.CMP_SLT: IROpcode.CMP_SGT,
                    IROpcode.CMP_SLE: IROpcode.CMP_SGE,
                    IROpcode.CMP_SGT: IROpcode.CMP_SLT,
                    IROpcode.CMP_SGE: IROpcode.CMP_SLE,
                    IROpcode.CMP_ULT: IROpcode.CMP_UGT,
                    IROpcode.CMP_ULE: IROpcode.CMP_UGE,
                    IROpcode.CMP_UGT: IROpcode.CMP_ULT,
                    IROpcode.CMP_UGE: IROpcode.CMP_ULE,
                }[eff_op]
                oct_d = oct_d.assume_cmp_const(swapped, val_key(ctx.function.name, rhs_v), int(lhs_v.value), truth=True)
            if oct_d.is_bottom():
                return SingleAbstractState.bottom()
            cur = SingleAbstractState(cur.scalars, oct_d, cur.heap, cur.concurrency)

            # Handle linear expression on LHS (e.g. `x + 1 < n` or `x - 1 >= 0`)
            if isinstance(lhs_v, IRRegister):
                cur = self._refine_linear_expr_cmp(eff_op, lhs_v, rhs_v, cur, ctx, depth)

        return cur

    def _maybe_refine_bool_source(
        self,
        reg: IRRegister,
        truth: bool,
        s: SingleAbstractState,
        ctx: TransferContext,
        depth: int,
    ) -> SingleAbstractState:
        def_pair = ctx.def_map.get(reg)
        if def_pair is None:
            return s
        _, def_ins = def_pair
        dop = def_ins.opcode
        if dop == IROpcode.CAST and def_ins.operands:
            src_t = def_ins.operands[0].ir_type
            if isinstance(src_t, (BoolType, PointerType)):
                return self._refine_cond_single(def_ins.operands[0], truth, s, ctx, depth + 1)
        elif dop in (
            IROpcode.LNOT,
            IROpcode.PHI,
            IROpcode.CMP_EQ,
            IROpcode.CMP_NE,
            IROpcode.CMP_SLT,
            IROpcode.CMP_SLE,
            IROpcode.CMP_SGT,
            IROpcode.CMP_SGE,
            IROpcode.CMP_ULT,
            IROpcode.CMP_ULE,
            IROpcode.CMP_UGT,
            IROpcode.CMP_UGE,
        ):
            return self._refine_cond_single(reg, truth, s, ctx, depth + 1)
        return s

    def _refine_linear_expr_cmp(
        self,
        eff_op: IROpcode,
        lhs_reg: IRRegister,
        rhs_v: IRValue,
        s: SingleAbstractState,
        ctx: TransferContext,
        depth: int,
    ) -> SingleAbstractState:
        if depth > 6:
            return s
        def_pair = ctx.def_map.get(lhs_reg)
        if def_pair is None:
            return s
        _, def_ins = def_pair
        if def_ins.opcode not in (IROpcode.ADD, IROpcode.SUB) or len(def_ins.operands) != 2:
            return s

        a_v, b_v = def_ins.operands[0], def_ins.operands[1]
        lk = val_key(ctx.function.name, lhs_reg)
        res_iv = s.get_scalar(lk).interval
        a_sc = self._eval_scalar(a_v, s, ctx)
        b_sc = self._eval_scalar(b_v, s, ctx)

        if def_ins.opcode == IROpcode.ADD:
            na_iv, nb_iv = Interval.backward_add(res_iv, a_sc.interval, b_sc.interval)
        else:
            na_iv, nb_iv = Interval.backward_sub(res_iv, a_sc.interval, b_sc.interval)
        if na_iv.is_bottom() or nb_iv.is_bottom():
            return SingleAbstractState.bottom()

        cur = s
        if isinstance(a_v, IRRegister):
            ak = val_key(ctx.function.name, a_v)
            cur = cur.set_scalar(ak, a_sc.meet(ScalarValue.from_interval(na_iv, a_sc.bit_width, a_sc.signed)))
        if isinstance(b_v, IRRegister):
            bk = val_key(ctx.function.name, b_v)
            cur = cur.set_scalar(bk, b_sc.meet(ScalarValue.from_interval(nb_iv, b_sc.bit_width, b_sc.signed)))

        # Octagon propagation for `x + c < y` => `x < y - c`
        if (
            self.config.enable_octagon_domain
            and isinstance(a_v, IRRegister)
            and isinstance(b_v, IRConst)
            and isinstance(b_v.value, int)
            and isinstance(rhs_v, IRRegister)
        ):
            c = int(b_v.value)
            offset = -c if def_ins.opcode == IROpcode.ADD else c
            oct_d = cur.octagon.assume_cmp_vars(
                eff_op, val_key(ctx.function.name, a_v), val_key(ctx.function.name, rhs_v), offset=offset, truth=True
            )
            if oct_d.is_bottom():
                return SingleAbstractState.bottom()
            cur = SingleAbstractState(cur.scalars, oct_d, cur.heap, cur.concurrency)
        return cur

    def _refine_switch_cases(
        self, sw_val: IRValue, cases: List[int], s: SingleAbstractState, ctx: TransferContext
    ) -> SingleAbstractState:
        if not isinstance(sw_val, IRRegister):
            if isinstance(sw_val, IRConst) and isinstance(sw_val.value, int):
                return s if int(sw_val.value) in cases else SingleAbstractState.bottom()
            return s
        rk = val_key(ctx.function.name, sw_val)
        sc = s.get_scalar(rk)
        acc = ScalarValue.bottom(sc.bit_width, sc.signed)
        for c in cases:
            acc = acc.join(sc.meet(ScalarValue.const(c, sc.bit_width, sc.signed)))
        if acc.is_bottom():
            return SingleAbstractState.bottom()
        return s.set_scalar(rk, acc, sync_oct=self.config.enable_octagon_domain)

    def _refine_switch_default(
        self, sw_val: IRValue, excluded: List[int], s: SingleAbstractState, ctx: TransferContext
    ) -> SingleAbstractState:
        if not isinstance(sw_val, IRRegister):
            if isinstance(sw_val, IRConst) and isinstance(sw_val.value, int):
                return SingleAbstractState.bottom() if int(sw_val.value) in excluded else s
            return s
        rk = val_key(ctx.function.name, sw_val)
        cur = s
        for c in excluded:
            iv = cur.get_scalar(rk).interval
            if iv.is_singleton() and iv.lo == c:
                return SingleAbstractState.bottom()
            nl, _ = Interval.refine_cmp(IROpcode.CMP_NE, iv, Interval.const(c), truth=True)
            if nl.is_bottom():
                return SingleAbstractState.bottom()
            if nl != iv:
                sc = cur.get_scalar(rk)
                cur = cur.set_scalar(rk, ScalarValue.from_interval(nl, sc.bit_width, sc.signed))
        return cur

    # ------------------------------------------------------------------
    # Diagnostics Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_diag(
        category: BugCategory,
        severity: BugSeverity,
        confidence: Confidence,
        message: str,
        fn_name: str,
        span: Optional[SourceSpan],
        secondary_spans: Optional[List[Tuple[str, SourceSpan]]] = None,
    ) -> Diagnostic:
        return Diagnostic(
            category=category,
            severity=severity,
            confidence=confidence,
            engine=EngineSource.ABSTRACT_INTERP,
            message=message,
            function_name=fn_name,
            span=span,
            secondary_spans=secondary_spans or [],
        )

    def _hazard_to_diag(
        self, h: HeapHazard, fn_name: str, span: Optional[SourceSpan]
    ) -> Diagnostic:
        sec: List[Tuple[str, SourceSpan]] = []
        if h.alloc_span is not None:
            sec.append(("allocated here", h.alloc_span))
        if h.free_span is not None:
            sec.append(("freed here", h.free_span))
        return self._make_diag(h.category, h.severity, h.confidence, h.message, fn_name, span, sec)

    @staticmethod
    def _emit_partition_diags(
        local_diags: List[Diagnostic], n_parts: int, ctx: TransferContext
    ) -> None:
        if not local_diags:
            return
        counts: Dict[Tuple[str, str, str, int], int] = {}
        first: Dict[Tuple[str, str, str, int], Diagnostic] = {}
        for d in local_diags:
            k = d.dedup_key
            counts[k] = counts.get(k, 0) + 1
            if k not in first:
                first[k] = d
            elif d.confidence.rank > first[k].confidence.rank:
                first[k] = d
        for k, d in first.items():
            # If bug occurred on strictly fewer than all active trace partitions, lower HIGH to MEDIUM
            if n_parts > 1 and counts[k] < n_parts and d.confidence == Confidence.HIGH:
                d = replace(d, confidence=Confidence.MEDIUM)
                if d.severity == BugSeverity.CRITICAL:
                    d = replace(d, severity=BugSeverity.HIGH)
            ctx.diagnostics.append(d)
