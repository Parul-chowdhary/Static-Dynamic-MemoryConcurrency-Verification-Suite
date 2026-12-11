"""Granger linear congruence domain (aZ + b) and StridedInterval reduced product.

Provides:
- :class:`CongruenceDomain`: Canonical representation of ``{ a*k + b | k in Z }``
  supporting exact ``leq``, ``join`` (GCD), ``meet`` (CRT / extended Euclidean),
  and sound arithmetic, bitwise, and shift transformers.
- :class:`StridedInterval`: Reduced product ``Interval x CongruenceDomain`` with
  exact inward bound tightening, alignment queries, and threshold widening.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from ..core.types import Type
from ..frontend.ir import IROpcode
from .interval import (
    DEFAULT_THRESHOLDS,
    NEG_INF,
    POS_INF,
    Bound,
    Interval,
    OverflowStatus,
    TernaryTruth,
    _c_div,
    _c_rem,
    is_inf,
)
from .lattice import AbstractDomain


def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Return ``(g, x, y)`` such that ``a*x + b*y == g == gcd(a, b) >= 0``."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return (-old_r, -old_s, -old_t)
    return (old_r, old_s, old_t)


def _v2(n: int) -> int:
    """2-adic valuation (number of trailing zero bits) of non-zero ``n``, or 64 if 0."""
    if n == 0:
        return 64
    return (n & -n).bit_length() - 1


@dataclass(frozen=True, slots=True)
class CongruenceDomain(AbstractDomain["CongruenceDomain"]):
    """Linear congruence domain ``a*Z + b`` with ``a >= 0`` and ``0 <= b < a`` (when ``a > 0``)."""

    a: int
    b: int
    _is_bot: bool = False

    def __post_init__(self) -> None:
        if self._is_bot:
            object.__setattr__(self, "a", 0)
            object.__setattr__(self, "b", 0)
            return
        a_norm = abs(int(self.a))
        b_norm = int(self.b)
        if a_norm > 0:
            b_norm = b_norm % a_norm
        object.__setattr__(self, "a", a_norm)
        object.__setattr__(self, "b", b_norm)

    @classmethod
    def bottom(cls) -> CongruenceDomain:
        return cls(0, 0, _is_bot=True)

    @classmethod
    def top(cls) -> CongruenceDomain:
        return cls(1, 0)

    @classmethod
    def const(cls, value: int) -> CongruenceDomain:
        return cls(0, int(value))

    @classmethod
    def mod(cls, stride: int, offset: int = 0) -> CongruenceDomain:
        return cls(stride, offset)

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and self.a == 1 and self.b == 0

    def is_singleton(self) -> bool:
        return (not self._is_bot) and self.a == 0

    def singleton_value(self) -> Optional[int]:
        return self.b if self.is_singleton() else None

    def contains(self, value: int) -> bool:
        if self._is_bot:
            return False
        if self.a == 0:
            return value == self.b
        return (value - self.b) % self.a == 0

    def is_aligned(self, alignment: int) -> TernaryTruth:
        """Check whether every concrete value in ``aZ + b`` is divisible by ``alignment``."""
        if self._is_bot or alignment <= 0:
            return TernaryTruth.DEFINITELY_FALSE
        if alignment == 1:
            return TernaryTruth.DEFINITELY_TRUE
        if self.a == 0:
            return TernaryTruth.DEFINITELY_TRUE if (self.b % alignment == 0) else TernaryTruth.DEFINITELY_FALSE
        if self.a % alignment == 0:
            return TernaryTruth.DEFINITELY_TRUE if (self.b % alignment == 0) else TernaryTruth.DEFINITELY_FALSE
        g = math.gcd(self.a, alignment)
        if self.b % g != 0:
            return TernaryTruth.DEFINITELY_FALSE
        return TernaryTruth.MAYBE

    def leq(self, other: CongruenceDomain) -> bool:
        if self._is_bot or other.is_top():
            return True
        if other._is_bot or self.is_top():
            return False
        if other.a == 0:
            return self.a == 0 and self.b == other.b
        return (self.a % other.a == 0) and ((self.b - other.b) % other.a == 0)

    def join(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        g = math.gcd(self.a, other.a, abs(self.b - other.b))
        return CongruenceDomain(g, self.b)

    def meet(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if self.is_top():
            return other
        if other.is_top():
            return self
        if self.a == 0 and other.a == 0:
            return self if self.b == other.b else CongruenceDomain.bottom()
        if self.a == 0:
            return self if (self.b - other.b) % other.a == 0 else CongruenceDomain.bottom()
        if other.a == 0:
            return other if (other.b - self.b) % self.a == 0 else CongruenceDomain.bottom()

        g, u, _ = extended_gcd(self.a, other.a)
        diff = other.b - self.b
        if diff % g != 0:
            return CongruenceDomain.bottom()
        lcm = (self.a // g) * other.a
        b_new = (self.b + self.a * (diff // g) * u) % lcm
        return CongruenceDomain(lcm, b_new)

    def widen(self, other: CongruenceDomain) -> CongruenceDomain:
        joined = self.join(other)
        # Guard against pathological multi-thousand-bit singleton/modulus chains
        if not joined._is_bot and joined.a > (1 << 64):
            return CongruenceDomain.top()
        return joined

    def narrow(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if self.is_top():
            return other
        res = self.meet(other)
        return self if res._is_bot else res

    # ------------------------------------------------------------------
    # Arithmetic & Bitwise Transformers
    # ------------------------------------------------------------------

    def neg(self) -> CongruenceDomain:
        if self._is_bot:
            return self
        return CongruenceDomain(self.a, -self.b)

    def bnot(self) -> CongruenceDomain:
        if self._is_bot:
            return self
        return CongruenceDomain(self.a, -self.b - 1)

    def add(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        return CongruenceDomain(math.gcd(self.a, other.a), self.b + other.b)

    def sub(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        return CongruenceDomain(math.gcd(self.a, other.a), self.b - other.b)

    def mul(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if (self.a == 0 and self.b == 0) or (other.a == 0 and other.b == 0):
            return CongruenceDomain.const(0)
        new_a = math.gcd(self.a * other.a, self.a * abs(other.b), other.a * abs(self.b))
        return CongruenceDomain(new_a, self.b * other.b)

    def sdiv(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if other.a == 0 and other.b == 0:
            return CongruenceDomain.bottom()
        if self.a == 0 and other.a == 0:
            return CongruenceDomain.const(_c_div(self.b, other.b))
        return CongruenceDomain.top()

    def srem(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if other.a == 0 and other.b == 0:
            return CongruenceDomain.bottom()
        if self.a == 0 and other.a == 0:
            return CongruenceDomain.const(_c_rem(self.b, other.b))
        return CongruenceDomain.top()

    def shl(self, shift: CongruenceDomain, shift_iv: Optional[Interval] = None) -> CongruenceDomain:
        if self._is_bot or shift._is_bot:
            return CongruenceDomain.bottom()
        if shift.a == 0:
            s = shift.b
            if s < 0 or s > 128:
                return CongruenceDomain.top()
            return self.mul(CongruenceDomain.const(1 << s))
        if shift_iv is not None and not shift_iv.is_bottom() and shift_iv.lo >= 0:
            s_lo = int(shift_iv.lo)
            if s_lo > 128:
                return CongruenceDomain.top()
            if shift_iv.is_singleton():
                return self.mul(CongruenceDomain.const(1 << s_lo))
            factor = 1 << s_lo
            new_a = math.gcd(self.a * factor, abs(self.b) * factor)
            return CongruenceDomain(new_a, 0)
        return CongruenceDomain.top()

    def ashr(self, shift: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or shift._is_bot:
            return CongruenceDomain.bottom()
        if shift.a == 0 and 0 <= shift.b <= 128:
            s = shift.b
            if self.a == 0:
                return CongruenceDomain.const(self.b >> s)
            p2 = 1 << s
            if self.a % p2 == 0:
                return CongruenceDomain(self.a // p2, self.b >> s)
        return CongruenceDomain.top()

    def band(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if self.a == 0 and other.a == 0:
            return CongruenceDomain.const(self.b & other.b)
        # Preserve low-bit alignment: bits below min(v2(a1), v2(a2)) are known in both
        k1 = _v2(self.a)
        k2 = _v2(other.a)
        # If one operand has a trailing zero bit at position j < v2(a) that forces bit j to 0:
        low_zero_k = 0
        if self.a == 0 or (k1 > 0 and (self.b & ((1 << k1) - 1)) == 0):
            # All bits < v2(b1) (if a==0) or < k1 (if b1%(1<<k1)==0) are 0
            z1 = _v2(self.b) if self.a == 0 else k1
            low_zero_k = max(low_zero_k, z1)
        if other.a == 0 or (k2 > 0 and (other.b & ((1 << k2) - 1)) == 0):
            z2 = _v2(other.b) if other.a == 0 else k2
            low_zero_k = max(low_zero_k, z2)
        k = min(k1, k2)
        eff_k = max(k, min(low_zero_k, 63))
        if eff_k > 0:
            stride = 1 << min(eff_k, 63)
            if low_zero_k >= eff_k and eff_k > k:
                return CongruenceDomain(stride, 0)
            return CongruenceDomain(1 << min(k, 63), self.b & other.b)
        return CongruenceDomain.top()

    def bor(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if self.a == 0 and other.a == 0:
            return CongruenceDomain.const(self.b | other.b)
        k = min(_v2(self.a), _v2(other.a), 63)
        if k > 0:
            return CongruenceDomain(1 << k, self.b | other.b)
        return CongruenceDomain.top()

    def bxor(self, other: CongruenceDomain) -> CongruenceDomain:
        if self._is_bot or other._is_bot:
            return CongruenceDomain.bottom()
        if self.a == 0 and other.a == 0:
            return CongruenceDomain.const(self.b ^ other.b)
        k = min(_v2(self.a), _v2(other.a), 63)
        if k > 0:
            return CongruenceDomain(1 << k, self.b ^ other.b)
        return CongruenceDomain.top()

    def wrap(self, bit_width: int, signed: bool) -> CongruenceDomain:
        if self._is_bot:
            return self
        if self.a == 0:
            mod = 1 << bit_width
            val = self.b % mod
            if signed and val >= (1 << (bit_width - 1)):
                val -= mod
            return CongruenceDomain.const(val)
        mod = 1 << bit_width
        return CongruenceDomain(math.gcd(self.a, mod), self.b)

    def __str__(self) -> str:
        if self._is_bot:
            return "Bottom"
        if self.is_top():
            return "Z"
        if self.a == 0:
            return str(self.b)
        if self.b == 0:
            return f"{self.a}Z"
        return f"{self.a}Z+{self.b}"


@dataclass(frozen=True, slots=True)
class StridedInterval(AbstractDomain["StridedInterval"]):
    """Reduced product of :class:`Interval` and :class:`CongruenceDomain`.

    Performs Granger's exact inward reduction:
    - Shrinks interval bounds to the nearest elements congruent to ``b (mod a)``
    - Collapses empty intersections to ``Bottom`` and singleton intervals to ``0Z + c``
    """

    interval: Interval
    congruence: CongruenceDomain

    def __post_init__(self) -> None:
        iv, cg = self._reduce_pair(self.interval, self.congruence)
        object.__setattr__(self, "interval", iv)
        object.__setattr__(self, "congruence", cg)

    @staticmethod
    def _reduce_pair(iv: Interval, cg: CongruenceDomain) -> Tuple[Interval, CongruenceDomain]:
        if iv.is_bottom() or cg.is_bottom():
            return (Interval.bottom(), CongruenceDomain.bottom())
        if iv.is_singleton():
            v = int(iv.lo)
            if not cg.contains(v):
                return (Interval.bottom(), CongruenceDomain.bottom())
            return (iv, CongruenceDomain.const(v))
        if cg.is_singleton():
            v = cg.b
            if not iv.contains(v):
                return (Interval.bottom(), CongruenceDomain.bottom())
            return (Interval.const(v), cg)
        if cg.a > 1:
            a, b = cg.a, cg.b
            new_lo: Bound = iv.lo
            new_hi: Bound = iv.hi
            if not is_inf(iv.lo):
                lo_i = int(iv.lo)
                new_lo = lo_i + ((b - lo_i) % a)
            if not is_inf(iv.hi):
                hi_i = int(iv.hi)
                new_hi = hi_i - ((hi_i - b) % a)
            if new_lo > new_hi:
                return (Interval.bottom(), CongruenceDomain.bottom())
            if new_lo == new_hi:
                v = int(new_lo)
                return (Interval.const(v), CongruenceDomain.const(v))
            iv = Interval(new_lo, new_hi)
        return (iv, cg)

    @classmethod
    def bottom(cls) -> StridedInterval:
        return cls(Interval.bottom(), CongruenceDomain.bottom())

    @classmethod
    def top(cls) -> StridedInterval:
        return cls(Interval.top(), CongruenceDomain.top())

    @classmethod
    def const(cls, value: int) -> StridedInterval:
        return cls(Interval.const(value), CongruenceDomain.const(value))

    @classmethod
    def from_interval(cls, interval: Interval) -> StridedInterval:
        return cls(interval, CongruenceDomain.top())

    @classmethod
    def from_type(cls, ir_type: Type) -> StridedInterval:
        return cls(Interval.from_type(ir_type), CongruenceDomain.top())

    @property
    def lo(self) -> Bound:
        return self.interval.lo

    @property
    def hi(self) -> Bound:
        return self.interval.hi

    @property
    def stride(self) -> int:
        return self.congruence.a

    @property
    def offset(self) -> int:
        return self.congruence.b

    def is_bottom(self) -> bool:
        return self.interval.is_bottom()

    def is_top(self) -> bool:
        return self.interval.is_top() and self.congruence.is_top()

    def is_singleton(self) -> bool:
        return self.interval.is_singleton()

    def singleton_value(self) -> Optional[int]:
        return self.interval.singleton_value()

    def contains(self, val: int) -> bool:
        return self.interval.contains(val) and self.congruence.contains(val)

    def is_aligned(self, alignment: int) -> TernaryTruth:
        if self.is_bottom():
            return TernaryTruth.DEFINITELY_FALSE
        return self.congruence.is_aligned(alignment)

    def leq(self, other: StridedInterval) -> bool:
        if self.is_bottom() or other.is_top():
            return True
        if other.is_bottom() or self.is_top():
            return False
        return self.interval.leq(other.interval) and self.congruence.leq(other.congruence)

    def join(self, other: StridedInterval) -> StridedInterval:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        return StridedInterval(
            self.interval.join(other.interval),
            self.congruence.join(other.congruence),
        )

    def meet(self, other: StridedInterval) -> StridedInterval:
        if self.is_bottom() or other.is_bottom():
            return StridedInterval.bottom()
        return StridedInterval(
            self.interval.meet(other.interval),
            self.congruence.meet(other.congruence),
        )

    def widen(self, other: StridedInterval) -> StridedInterval:
        return self.widen_with_thresholds(other, thresholds=())

    def widen_with_thresholds(
        self, other: StridedInterval, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> StridedInterval:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        return StridedInterval(
            self.interval.widen_with_thresholds(other.interval, thresholds),
            self.congruence.widen(other.congruence),
        )

    def narrow(self, other: StridedInterval) -> StridedInterval:
        if self.is_bottom() or other.is_bottom():
            return StridedInterval.bottom()
        return StridedInterval(
            self.interval.narrow(other.interval),
            self.congruence.narrow(other.congruence),
        )

    def narrow_bounded(self, other: StridedInterval) -> StridedInterval:
        if self.is_bottom() or other.is_bottom():
            return StridedInterval.bottom()
        return StridedInterval(
            self.interval.narrow_bounded(other.interval),
            self.congruence.narrow(other.congruence),
        )

    # ------------------------------------------------------------------
    # Sound Arithmetic & Bitwise Operations
    # ------------------------------------------------------------------

    def neg(self) -> StridedInterval:
        return StridedInterval(self.interval.neg(), self.congruence.neg())

    def bnot(self) -> StridedInterval:
        return StridedInterval(self.interval.bnot(), self.congruence.bnot())

    def add(self, other: StridedInterval) -> StridedInterval:
        return StridedInterval(
            self.interval.add(other.interval),
            self.congruence.add(other.congruence),
        )

    def sub(self, other: StridedInterval) -> StridedInterval:
        return StridedInterval(
            self.interval.sub(other.interval),
            self.congruence.sub(other.congruence),
        )

    def mul(self, other: StridedInterval) -> StridedInterval:
        return StridedInterval(
            self.interval.mul(other.interval),
            self.congruence.mul(other.congruence),
        )

    def sdiv(self, other: StridedInterval) -> StridedInterval:
        iv = self.interval.sdiv(other.interval)
        if iv.is_bottom():
            return StridedInterval.bottom()
        cg = self.congruence.sdiv(other.congruence)
        if (
            cg.is_top()
            and self.interval.lo >= 0
            and other.is_singleton()
            and other.lo > 0
            and self.congruence.a > 0
        ):
            d = int(other.lo)
            if self.congruence.a % d == 0:
                cg = CongruenceDomain(self.congruence.a // d, self.congruence.b // d)
        return StridedInterval(iv, cg)

    def udiv(self, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        iv = self.interval.udiv(other.interval, bit_width)
        return StridedInterval(iv, CongruenceDomain.top())

    def srem(self, other: StridedInterval) -> StridedInterval:
        iv = self.interval.srem(other.interval)
        if iv.is_bottom():
            return StridedInterval.bottom()
        cg = self.congruence.srem(other.congruence)
        if (
            cg.is_top()
            and self.interval.lo >= 0
            and other.is_singleton()
            and other.lo > 0
        ):
            m = int(other.lo)
            g = math.gcd(self.congruence.a, m)
            if g > 1:
                cg = CongruenceDomain(g, self.congruence.b)
        return StridedInterval(iv, cg)

    def urem(self, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        iv = self.interval.urem(other.interval, bit_width)
        if iv.is_bottom():
            return StridedInterval.bottom()
        cg = CongruenceDomain.top()
        if self.interval.lo >= 0 and other.is_singleton() and other.lo > 0:
            m = int(other.lo)
            g = math.gcd(self.congruence.a, m)
            if g > 1:
                cg = CongruenceDomain(g, self.congruence.b)
        return StridedInterval(iv, cg)

    def shl(self, shift: StridedInterval, bit_width: Optional[int] = 64) -> StridedInterval:
        return StridedInterval(
            self.interval.shl(shift.interval, bit_width=bit_width),
            self.congruence.shl(shift.congruence, shift_iv=shift.interval),
        )

    def ashr(self, shift: StridedInterval, bit_width: Optional[int] = 64) -> StridedInterval:
        return StridedInterval(
            self.interval.ashr(shift.interval, bit_width=bit_width),
            self.congruence.ashr(shift.congruence),
        )

    def lshr(self, shift: StridedInterval, bit_width: int = 64) -> StridedInterval:
        iv = self.interval.lshr(shift.interval, bit_width=bit_width)
        cg = self.congruence.ashr(shift.congruence) if self.interval.lo >= 0 else CongruenceDomain.top()
        return StridedInterval(iv, cg)

    def band(self, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        return StridedInterval(
            self.interval.band(other.interval, bit_width=bit_width),
            self.congruence.band(other.congruence),
        )

    def bor(self, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        return StridedInterval(
            self.interval.bor(other.interval, bit_width=bit_width),
            self.congruence.bor(other.congruence),
        )

    def bxor(self, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        return StridedInterval(
            self.interval.bxor(other.interval, bit_width=bit_width),
            self.congruence.bxor(other.congruence),
        )

    def wrap(self, bit_width: int, signed: bool) -> StridedInterval:
        return StridedInterval(
            self.interval.wrap(bit_width, signed),
            self.congruence.wrap(bit_width, signed),
        )

    def cast(self, src_type: Optional[Type], dst_type: Type) -> StridedInterval:
        iv = self.interval.cast(src_type, dst_type)
        cg = self.congruence if iv.lo == self.interval.lo and iv.hi == self.interval.hi else CongruenceDomain.top()
        return StridedInterval(iv, cg)

    def check_overflow(self, ir_type: Type) -> OverflowStatus:
        return self.interval.check_overflow(ir_type)

    def eval_cmp(self, op: IROpcode, other: StridedInterval, bit_width: int = 64) -> StridedInterval:
        iv_cmp = self.interval.eval_cmp(op, other.interval, bit_width=bit_width)
        if not iv_cmp.is_singleton():
            # Congruence mismatch can disprove equality or prove inequality!
            if op in (IROpcode.CMP_EQ, IROpcode.CMP_NE):
                if self.congruence.meet(other.congruence).is_bottom():
                    return StridedInterval.const(1 if op == IROpcode.CMP_NE else 0)
        return StridedInterval.from_interval(iv_cmp)

    @classmethod
    def refine_cmp(
        cls,
        op: IROpcode,
        lhs: StridedInterval,
        rhs: StridedInterval,
        truth: bool = True,
    ) -> Tuple[StridedInterval, StridedInterval]:
        nl_iv, nr_iv = Interval.refine_cmp(op, lhs.interval, rhs.interval, truth=truth)
        eff_op = op if truth else Interval.negate_cmp_op(op)
        nl_cg, nr_cg = lhs.congruence, rhs.congruence
        if eff_op == IROpcode.CMP_EQ:
            common_cg = nl_cg.meet(nr_cg)
            nl_cg = common_cg
            nr_cg = common_cg
        nl = cls(nl_iv, nl_cg)
        nr = cls(nr_iv, nr_cg)
        if nl.is_bottom() or nr.is_bottom():
            return (cls.bottom(), cls.bottom())
        return (nl, nr)

    def __str__(self) -> str:
        if self.is_bottom():
            return "Bottom"
        if self.congruence.is_top():
            return str(self.interval)
        if self.is_singleton():
            return f"[{self.lo}]"
        return f"{self.interval} & ({self.congruence})"
