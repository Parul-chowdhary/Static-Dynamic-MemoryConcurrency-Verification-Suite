"""Exact unbounded Interval abstract domain with sound arithmetic, bitwise ops, and refinement.

Represents integer intervals ``[lo, hi]`` where bounds are arbitrary-precision
Python ``int`` values or ``-math.inf`` / ``+math.inf``, together with:
- Exact C-semantics arithmetic (including truncation-toward-zero ``sdiv``/``srem``)
- O(bitwidth) exact bitwise ``&``, ``|``, ``^`` over bounded intervals via bit-DP
- Sound signed/unsigned shifts, comparisons, casts, and overflow classification
- Backward condition refinement (``refine_cmp``, ``refine_logical``, backward arithmetic)
- Cousot widening, threshold widening, and narrowing
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from ..core.types import BoolType, EnumType, IntType, PointerType, Type
from ..frontend.ir import IROpcode
from .lattice import AbstractDomain

Bound = Union[int, float]
NEG_INF: float = float("-inf")
POS_INF: float = float("inf")

DEFAULT_THRESHOLDS: Tuple[int, ...] = (
    -2147483648,
    -65536,
    -1024,
    -128,
    -16,
    -1,
    0,
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    255,
    256,
    1024,
    4096,
    65535,
    65536,
    2147483647,
    4294967295,
)


class OverflowStatus(str, Enum):
    NO_OVERFLOW = "no_overflow"
    MAY_OVERFLOW = "may_overflow"
    MUST_OVERFLOW = "must_overflow"


class TernaryTruth(str, Enum):
    DEFINITELY_FALSE = "false"
    DEFINITELY_TRUE = "true"
    MAYBE = "maybe"


def is_inf(b: Bound) -> bool:
    return isinstance(b, float) and math.isinf(b)


def is_neg_inf(b: Bound) -> bool:
    return b == NEG_INF


def is_pos_inf(b: Bound) -> bool:
    return b == POS_INF


def _b_neg(b: Bound) -> Bound:
    if b == NEG_INF:
        return POS_INF
    if b == POS_INF:
        return NEG_INF
    return -int(b)


def _b_add(a: Bound, b: Bound) -> Bound:
    if a == NEG_INF:
        return POS_INF if b == POS_INF else NEG_INF
    if a == POS_INF:
        return NEG_INF if b == NEG_INF else POS_INF
    if b == NEG_INF or b == POS_INF:
        return b
    return int(a) + int(b)


def _b_sub(a: Bound, b: Bound) -> Bound:
    return _b_add(a, _b_neg(b))


def _b_mul(a: Bound, b: Bound) -> Bound:
    # Interval convention: 0 * inf = 0
    if a == 0 or b == 0:
        return 0
    if is_inf(a) or is_inf(b):
        neg = (a < 0) ^ (b < 0)
        return NEG_INF if neg else POS_INF
    return int(a) * int(b)


def _c_div(a: int, b: int) -> int:
    """Exact C99 integer division truncating toward zero."""
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_rem(a: int, b: int) -> int:
    """Exact C99 integer remainder satisfying (a / b) * b + (a % b) == a."""
    return a - _c_div(a, b) * b


def _b_c_div_bound(a: Bound, b: int) -> Bound:
    """Divide bound ``a`` by non-zero integer ``b`` using C truncation toward zero."""
    if is_inf(a):
        neg = (a < 0) ^ (b < 0)
        return NEG_INF if neg else POS_INF
    return _c_div(int(a), b)


def _b_min(vals: Iterable[Bound]) -> Bound:
    it = iter(vals)
    m = next(it)
    for v in it:
        if v < m:
            m = v
    return m


def _b_max(vals: Iterable[Bound]) -> Bound:
    it = iter(vals)
    m = next(it)
    for v in it:
        if v > m:
            m = v
    return m


def _exact_bitwise_opt(
    a: int,
    b: int,
    c: int,
    d: int,
    op: str,
    width: int,
    want_max: bool,
) -> int:
    """Exact O(width) solver for min/max of (x op y) over x in [a,b], y in [c,d], 0 <= x,y < 2^width."""
    target = 1 if want_max else 0
    # 4-bit state index: bit0=lo1_t, bit1=hi1_t, bit2=lo2_t, bit3=hi2_t
    states = 1 << 15  # initial state (1, 1, 1, 1) -> index 15
    res = 0
    for k in range(width - 1, -1, -1):
        a_k = (a >> k) & 1
        b_k = (b >> k) & 1
        c_k = (c >> k) & 1
        d_k = (d >> k) & 1
        next_target = 0
        next_other = 0
        s_mask = states
        while s_mask:
            lsb = s_mask & -s_mask
            idx = lsb.bit_length() - 1
            s_mask ^= lsb
            lo1_t = idx & 1
            hi1_t = (idx >> 1) & 1
            lo2_t = (idx >> 2) & 1
            hi2_t = (idx >> 3) & 1

            x_lo = a_k if lo1_t else 0
            x_hi = b_k if hi1_t else 1
            y_lo = c_k if lo2_t else 0
            y_hi = d_k if hi2_t else 1

            for bx in range(x_lo, x_hi + 1):
                n_lo1 = 1 if (lo1_t and bx == a_k) else 0
                n_hi1 = 1 if (hi1_t and bx == b_k) else 0
                for by in range(y_lo, y_hi + 1):
                    if op == "&":
                        out_b = bx & by
                    elif op == "|":
                        out_b = bx | by
                    else:
                        out_b = bx ^ by
                    n_lo2 = 1 if (lo2_t and by == c_k) else 0
                    n_hi2 = 1 if (hi2_t and by == d_k) else 0
                    nidx = n_lo1 | (n_hi1 << 1) | (n_lo2 << 2) | (n_hi2 << 3)
                    if out_b == target:
                        next_target |= 1 << nidx
                    else:
                        next_other |= 1 << nidx
        if next_target:
            res |= target << k
            states = next_target
        else:
            res |= (1 - target) << k
            states = next_other
    return res


@dataclass(frozen=True, slots=True)
class Interval(AbstractDomain["Interval"]):
    """Closed unbounded integer interval ``[lo, hi]`` with ``lo <= hi``, or Bottom."""

    lo: Bound
    hi: Bound
    _is_bot: bool = False

    def __post_init__(self) -> None:
        if self._is_bot:
            object.__setattr__(self, "lo", 1)
            object.__setattr__(self, "hi", 0)
            return
        if self.lo == POS_INF or self.hi == NEG_INF or self.lo > self.hi:
            object.__setattr__(self, "_is_bot", True)
            object.__setattr__(self, "lo", 1)
            object.__setattr__(self, "hi", 0)
            return
        if not is_inf(self.lo):
            object.__setattr__(self, "lo", int(self.lo))
        if not is_inf(self.hi):
            object.__setattr__(self, "hi", int(self.hi))

    @classmethod
    def bottom(cls) -> Interval:
        return cls(1, 0, _is_bot=True)

    @classmethod
    def top(cls) -> Interval:
        return cls(NEG_INF, POS_INF, _is_bot=False)

    @classmethod
    def const(cls, value: int) -> Interval:
        v = int(value)
        return cls(v, v)

    @classmethod
    def range(cls, lo: Bound, hi: Bound) -> Interval:
        return cls(lo, hi)

    @classmethod
    def non_negative(cls) -> Interval:
        return cls(0, POS_INF)

    @classmethod
    def boolean(cls, val: Optional[bool] = None) -> Interval:
        if val is None:
            return cls(0, 1)
        return cls.const(1 if val else 0)

    @classmethod
    def from_type(cls, ir_type: Type) -> Interval:
        """Return sound full value range for an integer/bool/enum/pointer IR type."""
        if isinstance(ir_type, BoolType):
            return cls(0, 1)
        if isinstance(ir_type, IntType):
            return cls(ir_type.min_value, ir_type.max_value)
        if isinstance(ir_type, EnumType):
            return cls(-(1 << 31), (1 << 31) - 1)
        if isinstance(ir_type, PointerType):
            return cls(0, (1 << 64) - 1)
        return cls.top()

    # ------------------------------------------------------------------
    # Lattice Interface
    # ------------------------------------------------------------------

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and self.lo == NEG_INF and self.hi == POS_INF

    def is_singleton(self) -> bool:
        return (not self._is_bot) and (not is_inf(self.lo)) and self.lo == self.hi

    def singleton_value(self) -> Optional[int]:
        if self.is_singleton():
            return int(self.lo)
        return None

    def is_bounded(self) -> bool:
        return (not self._is_bot) and (not is_inf(self.lo)) and (not is_inf(self.hi))

    def contains(self, val: int) -> bool:
        if self._is_bot:
            return False
        return self.lo <= val <= self.hi

    def width(self) -> Bound:
        if self._is_bot:
            return 0
        if is_inf(self.lo) or is_inf(self.hi):
            return POS_INF
        return int(self.hi) - int(self.lo) + 1

    def leq(self, other: Interval) -> bool:
        if self._is_bot or other.is_top():
            return True
        if other._is_bot or self.is_top():
            return False
        return other.lo <= self.lo and self.hi <= other.hi

    def join(self, other: Interval) -> Interval:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def meet(self, other: Interval) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return Interval.bottom()
        return Interval(lo, hi)

    def widen(self, other: Interval) -> Interval:
        return self.widen_with_thresholds(other, thresholds=())

    def widen_with_thresholds(
        self, other: Interval, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> Interval:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        if other.lo >= self.lo:
            new_lo: Bound = self.lo
        else:
            cand = [t for t in thresholds if t <= other.lo]
            new_lo = max(cand) if cand else NEG_INF

        if other.hi <= self.hi:
            new_hi: Bound = self.hi
        else:
            cand_hi = [t for t in thresholds if t >= other.hi]
            new_hi = min(cand_hi) if cand_hi else POS_INF
        return Interval(new_lo, new_hi)

    def narrow(self, other: Interval) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        new_lo = other.lo if self.lo == NEG_INF else self.lo
        new_hi = other.hi if self.hi == POS_INF else self.hi
        if new_lo > new_hi:
            return Interval.bottom()
        return Interval(new_lo, new_hi)

    def narrow_bounded(self, other: Interval) -> Interval:
        """Aggressive bounded narrowing suitable after threshold widening under fixed step cap."""
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return self
        return Interval(lo, hi)

    # ------------------------------------------------------------------
    # Arithmetic Transformers
    # ------------------------------------------------------------------

    def neg(self) -> Interval:
        if self._is_bot:
            return self
        return Interval(_b_neg(self.hi), _b_neg(self.lo))

    def abs(self) -> Interval:
        if self._is_bot:
            return self
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return self.neg()
        return Interval(0, max(_b_neg(self.lo), self.hi))

    def add(self, other: Interval) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        return Interval(_b_add(self.lo, other.lo), _b_add(self.hi, other.hi))

    def sub(self, other: Interval) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        return Interval(_b_sub(self.lo, other.hi), _b_sub(self.hi, other.lo))

    def mul(self, other: Interval) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        if self.is_singleton() and self.lo == 0:
            return Interval.const(0)
        if other.is_singleton() and other.lo == 0:
            return Interval.const(0)
        prods = (
            _b_mul(self.lo, other.lo),
            _b_mul(self.lo, other.hi),
            _b_mul(self.hi, other.lo),
            _b_mul(self.hi, other.hi),
        )
        return Interval(_b_min(prods), _b_max(prods))

    def div_zero_status(self, divisor: Interval) -> TernaryTruth:
        """Classify whether division by ``divisor`` is safe, may div-by-zero, or must div-by-zero."""
        if divisor._is_bot:
            return TernaryTruth.DEFINITELY_FALSE
        if divisor.is_singleton() and divisor.lo == 0:
            return TernaryTruth.DEFINITELY_TRUE
        if divisor.contains(0):
            return TernaryTruth.MAYBE
        return TernaryTruth.DEFINITELY_FALSE

    def sdiv(self, other: Interval) -> Interval:
        """Sound C signed division (truncating toward zero) excluding divisor 0."""
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        neg_part = other.meet(Interval(NEG_INF, -1))
        pos_part = other.meet(Interval(1, POS_INF))
        parts: List[Interval] = []
        for div_sub in (neg_part, pos_part):
            if div_sub._is_bot:
                continue
            # Extremes occur at endpoints of self and endpoints closest/farthest from 0 in div_sub
            cand_divs: List[int] = []
            for d_end in (div_sub.lo, div_sub.hi):
                if not is_inf(d_end):
                    cand_divs.append(int(d_end))
            # If infinite end exists, division by large magnitude approaches 0
            has_inf_div = is_inf(div_sub.lo) or is_inf(div_sub.hi)
            vals: List[Bound] = []
            for d_val in cand_divs:
                vals.append(_b_c_div_bound(self.lo, d_val))
                vals.append(_b_c_div_bound(self.hi, d_val))
            if has_inf_div:
                vals.append(0)
            parts.append(Interval(_b_min(vals), _b_max(vals)))
        if not parts:
            return Interval.bottom()
        return AbstractDomain.join_many(Interval.bottom(), parts)

    def udiv(self, other: Interval, bit_width: int = 64) -> Interval:
        """Sound unsigned division over ``bit_width``-bit representation."""
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        u_self = self.to_unsigned_range(bit_width)
        u_other = other.to_unsigned_range(bit_width)
        return u_self.sdiv(u_other)

    def srem(self, other: Interval) -> Interval:
        """Sound C signed remainder (sign matches dividend, magnitude < |divisor|)."""
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        non_zero_div = other.meet(Interval(NEG_INF, -1)).join(other.meet(Interval(1, POS_INF)))
        if non_zero_div._is_bot:
            return Interval.bottom()
        if self.is_singleton() and non_zero_div.is_singleton():
            return Interval.const(_c_rem(int(self.lo), int(non_zero_div.lo)))

        abs_div = non_zero_div.abs()
        max_rem: Bound = POS_INF if is_pos_inf(abs_div.hi) else int(abs_div.hi) - 1
        if max_rem < 0:
            max_rem = 0

        if self.lo >= 0:
            upper = min(self.hi, max_rem)
            return Interval(0, upper)
        if self.hi <= 0:
            lower = max(self.lo, _b_neg(max_rem))
            return Interval(lower, 0)
        return Interval(max(self.lo, _b_neg(max_rem)), min(self.hi, max_rem))

    def urem(self, other: Interval, bit_width: int = 64) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        u_self = self.to_unsigned_range(bit_width)
        u_other = other.to_unsigned_range(bit_width)
        return u_self.srem(u_other)

    # ------------------------------------------------------------------
    # Shifts & Bitwise Transformers
    # ------------------------------------------------------------------

    def shl(self, shift: Interval, bit_width: Optional[int] = 64) -> Interval:
        if self._is_bot or shift._is_bot:
            return Interval.bottom()
        max_s = (bit_width - 1) if bit_width is not None else 128
        valid_shift = shift.meet(Interval(0, max_s))
        if valid_shift._is_bot:
            # Undefined shift count -> sound top for type
            return self._top_for_width(bit_width, signed=True)
        if is_inf(valid_shift.hi):
            return Interval.top()
        s_lo = int(valid_shift.lo)
        s_hi = int(valid_shift.hi)
        if s_hi > 128:
            return Interval.top()
        cands = (
            _b_mul(self.lo, 1 << s_lo),
            _b_mul(self.lo, 1 << s_hi),
            _b_mul(self.hi, 1 << s_lo),
            _b_mul(self.hi, 1 << s_hi),
        )
        raw = Interval(_b_min(cands), _b_max(cands))
        if bit_width is not None and shift != valid_shift:
            return raw.join(self._top_for_width(bit_width, signed=True))
        return raw

    def ashr(self, shift: Interval, bit_width: Optional[int] = 64) -> Interval:
        if self._is_bot or shift._is_bot:
            return Interval.bottom()
        max_s = (bit_width - 1) if bit_width is not None else 128
        valid_shift = shift.meet(Interval(0, max_s))
        if valid_shift._is_bot:
            return self._top_for_width(bit_width, signed=True)
        s_lo = int(valid_shift.lo)
        s_hi = int(valid_shift.hi) if not is_inf(valid_shift.hi) else max_s

        def rshift(b: Bound, s: int) -> Bound:
            if is_inf(b):
                return b
            return int(b) >> min(s, 256)

        vals = (
            rshift(self.lo, s_lo),
            rshift(self.lo, s_hi),
            rshift(self.hi, s_lo),
            rshift(self.hi, s_hi),
        )
        return Interval(_b_min(vals), _b_max(vals))

    def lshr(self, shift: Interval, bit_width: int = 64) -> Interval:
        if self._is_bot or shift._is_bot:
            return Interval.bottom()
        u_self = self.to_unsigned_range(bit_width)
        return u_self.ashr(shift, bit_width=bit_width)

    def bnot(self) -> Interval:
        """Exact bitwise NOT ``~x == -x - 1``."""
        if self._is_bot:
            return self
        return Interval(_b_sub(_b_neg(self.hi), 1), _b_sub(_b_neg(self.lo), 1))

    def band(self, other: Interval, bit_width: int = 64) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        if self.is_singleton() and other.is_singleton():
            return Interval.const(int(self.lo) & int(other.lo))
        # Fast sound bound: non-negative mask clamps result into [0, rhs.hi]
        if other.lo >= 0 and not is_inf(other.hi) and self.lo < 0 and is_inf(self.lo):
            return Interval(0, int(other.hi))
        if self.lo >= 0 and not is_inf(self.hi) and other.lo < 0 and is_inf(other.lo):
            return Interval(0, int(self.hi))
        return self._bitwise_dispatch(other, "&", bit_width)

    def bor(self, other: Interval, bit_width: int = 64) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        if self.is_singleton() and other.is_singleton():
            return Interval.const(int(self.lo) | int(other.lo))
        return self._bitwise_dispatch(other, "|", bit_width)

    def bxor(self, other: Interval, bit_width: int = 64) -> Interval:
        if self._is_bot or other._is_bot:
            return Interval.bottom()
        if self.is_singleton() and other.is_singleton():
            return Interval.const(int(self.lo) ^ int(other.lo))
        return self._bitwise_dispatch(other, "^", bit_width)

    def _bitwise_dispatch(self, other: Interval, op: str, bit_width: int) -> Interval:
        w = max(1, min(bit_width, 64))
        mask = (1 << w) - 1
        # Check non-negative bounded fast path
        if self.is_bounded() and other.is_bounded() and self.lo >= 0 and other.lo >= 0:
            max_v = max(int(self.hi), int(other.hi))
            eff_w = max(1, max_v.bit_length())
            if eff_w <= 64:
                lo_v = _exact_bitwise_opt(int(self.lo), int(self.hi), int(other.lo), int(other.hi), op, eff_w, False)
                hi_v = _exact_bitwise_opt(int(self.lo), int(self.hi), int(other.lo), int(other.hi), op, eff_w, True)
                return Interval(lo_v, hi_v)

        # General bounded or partially-bounded bitwidth path via unsigned quadrants
        u1 = self._to_unsigned_quadrants(w, mask)
        u2 = other._to_unsigned_quadrants(w, mask)
        if not u1 or not u2:
            if op == "&":
                if self.lo >= 0 and other.lo >= 0:
                    hi_b = min(self.hi, other.hi)
                    return Interval(0, hi_b)
            return Interval.top()

        res = Interval.bottom()
        sign_bit = 1 << (w - 1)
        for a, b in u1:
            for c, d in u2:
                lo_u = _exact_bitwise_opt(a, b, c, d, op, w, False)
                hi_u = _exact_bitwise_opt(a, b, c, d, op, w, True)
                # Convert unsigned [lo_u, hi_u] back cleanly; if crosses sign bit, split
                if hi_u < sign_bit:
                    res = res.join(Interval(lo_u, hi_u))
                elif lo_u >= sign_bit:
                    res = res.join(Interval(lo_u - (1 << w), hi_u - (1 << w)))
                else:
                    res = res.join(Interval(-(1 << (w - 1)), (1 << (w - 1)) - 1))
        return res

    def _to_unsigned_quadrants(self, width: int, mask: int) -> List[Tuple[int, int]]:
        if not self.is_bounded():
            return []
        lo_i = int(self.lo)
        hi_i = int(self.hi)
        if hi_i - lo_i >= mask:
            return [(0, mask)]
        mod = 1 << width
        if lo_i >= 0 and hi_i <= mask:
            return [(lo_i, hi_i)]
        if lo_i < 0 and hi_i < 0 and lo_i >= -(1 << (width - 1)):
            return [(lo_i + mod, hi_i + mod)]
        if lo_i < 0 <= hi_i and lo_i >= -(1 << (width - 1)) and hi_i < (1 << (width - 1)):
            return [(0, hi_i), (lo_i + mod, mask)]
        return [(0, mask)]

    def to_unsigned_range(self, bit_width: int = 64) -> Interval:
        if self._is_bot:
            return self
        max_u = (1 << bit_width) - 1
        if is_inf(self.lo) or is_inf(self.hi):
            if self.lo >= 0 and self.hi <= max_u:
                return self
            return Interval(0, max_u)
        lo_i = int(self.lo)
        hi_i = int(self.hi)
        if 0 <= lo_i and hi_i <= max_u:
            return self
        if hi_i - lo_i >= max_u:
            return Interval(0, max_u)
        mod = 1 << bit_width
        lo_u = lo_i & max_u
        hi_u = hi_i & max_u
        if lo_u <= hi_u:
            return Interval(lo_u, hi_u)
        return Interval(0, max_u)

    @staticmethod
    def _top_for_width(bit_width: Optional[int], signed: bool) -> Interval:
        if bit_width is None:
            return Interval.top()
        if signed:
            return Interval(-(1 << (bit_width - 1)), (1 << (bit_width - 1)) - 1)
        return Interval(0, (1 << bit_width) - 1)

    # ------------------------------------------------------------------
    # Wrapping, Casting & Overflow Checking
    # ------------------------------------------------------------------

    def wrap(self, bit_width: int, signed: bool) -> Interval:
        """Modulo wrap interval to ``bit_width``-bit signed or unsigned range."""
        if self._is_bot:
            return self
        if bit_width == 1 and not signed:
            return Interval.const(0) if self == Interval.const(0) else (
                Interval.const(1) if not self.contains(0) else Interval(0, 1)
            )
        mod = 1 << bit_width
        min_v = -(1 << (bit_width - 1)) if signed else 0
        max_v = (1 << (bit_width - 1)) - 1 if signed else mod - 1
        if self.lo >= min_v and self.hi <= max_v:
            return self
        if is_inf(self.lo) or is_inf(self.hi) or (int(self.hi) - int(self.lo) >= mod - 1):
            return Interval(min_v, max_v)
        lo_m = int(self.lo) % mod
        hi_m = int(self.hi) % mod
        if signed:
            half = 1 << (bit_width - 1)
            lo_s = lo_m - mod if lo_m >= half else lo_m
            hi_s = hi_m - mod if hi_m >= half else hi_m
            if lo_s <= hi_s and (int(self.hi) - int(self.lo) == hi_s - lo_s):
                return Interval(lo_s, hi_s)
            return Interval(min_v, max_v)
        if lo_m <= hi_m:
            return Interval(lo_m, hi_m)
        return Interval(0, max_v)

    def cast(self, src_type: Optional[Type], dst_type: Type) -> Interval:
        """Sound integer/bool/pointer cast transformer."""
        if self._is_bot:
            return self
        if isinstance(dst_type, BoolType):
            if self == Interval.const(0):
                return Interval.const(0)
            if not self.contains(0):
                return Interval.const(1)
            return Interval(0, 1)
        if isinstance(dst_type, IntType):
            return self.wrap(dst_type.bit_width, dst_type.signed)
        if isinstance(dst_type, PointerType):
            return self.wrap(64, False)
        return self

    def check_overflow(self, ir_type: Type) -> OverflowStatus:
        """Check whether this exact mathematical interval overflows ``ir_type``."""
        if self._is_bot:
            return OverflowStatus.NO_OVERFLOW
        if not isinstance(ir_type, IntType):
            return OverflowStatus.NO_OVERFLOW
        min_v = ir_type.min_value
        max_v = ir_type.max_value
        if self.lo >= min_v and self.hi <= max_v:
            return OverflowStatus.NO_OVERFLOW
        if self.hi < min_v or self.lo > max_v:
            return OverflowStatus.MUST_OVERFLOW
        return OverflowStatus.MAY_OVERFLOW

    # ------------------------------------------------------------------
    # Comparisons & Logical Operations
    # ------------------------------------------------------------------

    def to_bool_interval(self) -> Interval:
        if self._is_bot:
            return self
        if self.is_singleton() and self.lo == 0:
            return Interval.const(0)
        if not self.contains(0):
            return Interval.const(1)
        return Interval(0, 1)

    def lnot(self) -> Interval:
        if self._is_bot:
            return self
        b = self.to_bool_interval()
        if b.is_singleton():
            return Interval.const(1 if b.lo == 0 else 0)
        return Interval(0, 1)

    def eval_cmp(self, op: IROpcode, other: Interval, bit_width: int = 64) -> Interval:
        """Evaluate comparison ``self <op> other`` returning boolean interval in ``[0, 1]``."""
        if self._is_bot or other._is_bot:
            return Interval.bottom()

        lhs, rhs = self, other
        if op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE, IROpcode.CMP_UGT, IROpcode.CMP_UGE):
            lhs = self.to_unsigned_range(bit_width)
            rhs = other.to_unsigned_range(bit_width)

        if op == IROpcode.CMP_EQ:
            if lhs.is_singleton() and rhs.is_singleton():
                return Interval.boolean(lhs.lo == rhs.lo)
            if lhs.meet(rhs).is_bottom():
                return Interval.boolean(False)
            return Interval.boolean(None)
        if op == IROpcode.CMP_NE:
            if lhs.is_singleton() and rhs.is_singleton():
                return Interval.boolean(lhs.lo != rhs.lo)
            if lhs.meet(rhs).is_bottom():
                return Interval.boolean(True)
            return Interval.boolean(None)
        if op in (IROpcode.CMP_SLT, IROpcode.CMP_ULT):
            if lhs.hi < rhs.lo:
                return Interval.boolean(True)
            if lhs.lo >= rhs.hi:
                return Interval.boolean(False)
            return Interval.boolean(None)
        if op in (IROpcode.CMP_SLE, IROpcode.CMP_ULE):
            if lhs.hi <= rhs.lo:
                return Interval.boolean(True)
            if lhs.lo > rhs.hi:
                return Interval.boolean(False)
            return Interval.boolean(None)
        if op in (IROpcode.CMP_SGT, IROpcode.CMP_UGT):
            return rhs.eval_cmp(IROpcode.CMP_SLT, lhs, bit_width)
        if op in (IROpcode.CMP_SGE, IROpcode.CMP_UGE):
            return rhs.eval_cmp(IROpcode.CMP_SLE, lhs, bit_width)
        return Interval.boolean(None)

    # ------------------------------------------------------------------
    # Backward Refinement Operators
    # ------------------------------------------------------------------

    @staticmethod
    def negate_cmp_op(op: IROpcode) -> IROpcode:
        return {
            IROpcode.CMP_EQ: IROpcode.CMP_NE,
            IROpcode.CMP_NE: IROpcode.CMP_EQ,
            IROpcode.CMP_SLT: IROpcode.CMP_SGE,
            IROpcode.CMP_SLE: IROpcode.CMP_SGT,
            IROpcode.CMP_SGT: IROpcode.CMP_SLE,
            IROpcode.CMP_SGE: IROpcode.CMP_SLT,
            IROpcode.CMP_ULT: IROpcode.CMP_UGE,
            IROpcode.CMP_ULE: IROpcode.CMP_UGT,
            IROpcode.CMP_UGT: IROpcode.CMP_ULE,
            IROpcode.CMP_UGE: IROpcode.CMP_ULT,
        }[op]

    @classmethod
    def refine_cmp(
        cls,
        op: IROpcode,
        lhs: Interval,
        rhs: Interval,
        truth: bool = True,
    ) -> Tuple[Interval, Interval]:
        """Refine ``(lhs, rhs)`` under the assumption that ``(lhs <op> rhs) == truth``."""
        if lhs._is_bot or rhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        eff_op = op if truth else cls.negate_cmp_op(op)

        if eff_op == IROpcode.CMP_EQ:
            common = lhs.meet(rhs)
            return (common, common)

        if eff_op == IROpcode.CMP_NE:
            new_l = lhs
            new_r = rhs
            if rhs.is_singleton():
                c = int(rhs.lo)
                if new_l.lo == c and new_l.hi == c:
                    return (Interval.bottom(), Interval.bottom())
                if new_l.lo == c:
                    new_l = Interval(c + 1, new_l.hi)
                elif new_l.hi == c:
                    new_l = Interval(new_l.lo, c - 1)
            if lhs.is_singleton():
                c = int(lhs.lo)
                if new_r.lo == c and new_r.hi == c:
                    return (Interval.bottom(), Interval.bottom())
                if new_r.lo == c:
                    new_r = Interval(c + 1, new_r.hi)
                elif new_r.hi == c:
                    new_r = Interval(new_r.lo, c - 1)
            return (new_l, new_r)

        if eff_op == IROpcode.CMP_SLT:
            new_l = lhs.meet(Interval(NEG_INF, _b_sub(rhs.hi, 1)))
            new_r = rhs.meet(Interval(_b_add(lhs.lo, 1), POS_INF))
            if new_l._is_bot or new_r._is_bot:
                return (Interval.bottom(), Interval.bottom())
            return (new_l, new_r)

        if eff_op == IROpcode.CMP_SLE:
            new_l = lhs.meet(Interval(NEG_INF, rhs.hi))
            new_r = rhs.meet(Interval(lhs.lo, POS_INF))
            if new_l._is_bot or new_r._is_bot:
                return (Interval.bottom(), Interval.bottom())
            return (new_l, new_r)

        if eff_op == IROpcode.CMP_SGT:
            nr, nl = cls.refine_cmp(IROpcode.CMP_SLT, rhs, lhs, truth=True)
            return (nl, nr)

        if eff_op == IROpcode.CMP_SGE:
            nr, nl = cls.refine_cmp(IROpcode.CMP_SLE, rhs, lhs, truth=True)
            return (nl, nr)

        # Unsigned comparisons: exact when non-negative, sound guard when mixed signedness
        if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE, IROpcode.CMP_UGT, IROpcode.CMP_UGE):
            signed_equiv = {
                IROpcode.CMP_ULT: IROpcode.CMP_SLT,
                IROpcode.CMP_ULE: IROpcode.CMP_SLE,
                IROpcode.CMP_UGT: IROpcode.CMP_SGT,
                IROpcode.CMP_UGE: IROpcode.CMP_SGE,
            }[eff_op]
            if lhs.lo >= 0 and rhs.lo >= 0:
                return cls.refine_cmp(signed_equiv, lhs, rhs, truth=True)
            # If rhs is known non-negative and lhs <u rhs (or <=u), lhs cannot be negative
            if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE) and rhs.lo >= 0:
                nonneg_l = lhs.meet(Interval(0, POS_INF))
                if not nonneg_l._is_bot:
                    return cls.refine_cmp(signed_equiv, nonneg_l, rhs, truth=True)
            if eff_op in (IROpcode.CMP_UGT, IROpcode.CMP_UGE) and lhs.lo >= 0:
                nonneg_r = rhs.meet(Interval(0, POS_INF))
                if not nonneg_r._is_bot:
                    return cls.refine_cmp(signed_equiv, lhs, nonneg_r, truth=True)
            return (lhs, rhs)

        return (lhs, rhs)

    @classmethod
    def refine_logical(
        cls,
        op: str,
        lhs: Interval,
        rhs: Interval,
        target_bool: bool,
    ) -> Tuple[Interval, Interval]:
        """Backward refine ``lhs <op> rhs == target_bool`` for ``op in ('&&', '||', '!')``."""
        if lhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        if op == "!":
            nl, _ = cls.refine_cmp(IROpcode.CMP_NE, lhs, Interval.const(0), truth=not target_bool)
            return (nl, rhs)
        if rhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        if op == "&&":
            if target_bool:
                nl, _ = cls.refine_cmp(IROpcode.CMP_NE, lhs, Interval.const(0), truth=True)
                nr, _ = cls.refine_cmp(IROpcode.CMP_NE, rhs, Interval.const(0), truth=True)
                if nl._is_bot or nr._is_bot:
                    return (Interval.bottom(), Interval.bottom())
                return (nl, nr)
            # False: either lhs==0 or rhs==0
            l_zero = lhs.meet(Interval.const(0))
            r_zero = rhs.meet(Interval.const(0))
            l_nz, _ = cls.refine_cmp(IROpcode.CMP_NE, lhs, Interval.const(0), truth=True)
            r_nz, _ = cls.refine_cmp(IROpcode.CMP_NE, rhs, Interval.const(0), truth=True)
            # Disjunction of (lhs==0, rhs) and (lhs!=0, rhs==0)
            opt1 = (l_zero, rhs) if not l_zero._is_bot else (Interval.bottom(), Interval.bottom())
            opt2 = (l_nz, r_zero) if (not l_nz._is_bot and not r_zero._is_bot) else (Interval.bottom(), Interval.bottom())
            return (opt1[0].join(opt2[0]), opt1[1].join(opt2[1]))
        if op == "||":
            if not target_bool:
                nl = lhs.meet(Interval.const(0))
                nr = rhs.meet(Interval.const(0))
                if nl._is_bot or nr._is_bot:
                    return (Interval.bottom(), Interval.bottom())
                return (nl, nr)
            l_nz, _ = cls.refine_cmp(IROpcode.CMP_NE, lhs, Interval.const(0), truth=True)
            r_nz, _ = cls.refine_cmp(IROpcode.CMP_NE, rhs, Interval.const(0), truth=True)
            opt1 = (l_nz, rhs) if not l_nz._is_bot else (Interval.bottom(), Interval.bottom())
            opt2 = (lhs.meet(Interval.const(0)), r_nz) if (lhs.contains(0) and not r_nz._is_bot) else (Interval.bottom(), Interval.bottom())
            return (opt1[0].join(opt2[0]), opt1[1].join(opt2[1]))
        return (lhs, rhs)

    @staticmethod
    def backward_add(res: Interval, lhs: Interval, rhs: Interval) -> Tuple[Interval, Interval]:
        """Refine ``(lhs, rhs)`` given ``res == lhs + rhs``."""
        if res._is_bot or lhs._is_bot or rhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        nl = lhs.meet(res.sub(rhs))
        nr = rhs.meet(res.sub(lhs))
        if nl._is_bot or nr._is_bot:
            return (Interval.bottom(), Interval.bottom())
        return (nl, nr)

    @staticmethod
    def backward_sub(res: Interval, lhs: Interval, rhs: Interval) -> Tuple[Interval, Interval]:
        """Refine ``(lhs, rhs)`` given ``res == lhs - rhs``."""
        if res._is_bot or lhs._is_bot or rhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        nl = lhs.meet(res.add(rhs))
        nr = rhs.meet(lhs.sub(res))
        if nl._is_bot or nr._is_bot:
            return (Interval.bottom(), Interval.bottom())
        return (nl, nr)

    @staticmethod
    def backward_mul(res: Interval, lhs: Interval, rhs: Interval) -> Tuple[Interval, Interval]:
        """Refine ``(lhs, rhs)`` given ``res == lhs * rhs``."""
        if res._is_bot or lhs._is_bot or rhs._is_bot:
            return (Interval.bottom(), Interval.bottom())
        nl = lhs if rhs.contains(0) else lhs.meet(res.sdiv(rhs))
        nr = rhs if lhs.contains(0) else rhs.meet(res.sdiv(lhs))
        if nl._is_bot or nr._is_bot:
            return (Interval.bottom(), Interval.bottom())
        return (nl, nr)

    def __str__(self) -> str:
        if self._is_bot:
            return "Bottom"
        if self.is_top():
            return "[-inf, +inf]"
        if self.is_singleton():
            return f"[{self.lo}]"
        lo_s = "-inf" if self.lo == NEG_INF else str(self.lo)
        hi_s = "+inf" if self.hi == POS_INF else str(self.hi)
        return f"[{lo_s}, {hi_s}]"
