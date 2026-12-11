"""Tri-state known-bits domain, Sign/NonZero domain, and Interval reduction.

Provides:
- :class:`BitmaskDomain`: Tri-state ``(zeros, ones, unknown)`` bitwise abstraction
  with sound O(1) bit-parallel addition/subtraction/bitwise transformers
- :class:`SignDomain`: 8-element sign lattice over ``{NEG, ZERO, POS}`` atoms
- :class:`BitmaskSignInterval`: Reduced product of ``BitmaskDomain x SignDomain x Interval``
  performing mutual bound, sign-bit, leading-bit, and zero-exclusion tightening
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import Optional, Sequence, Tuple

from ..core.types import BoolType, IntType, Type
from ..frontend.ir import IROpcode
from .interval import DEFAULT_THRESHOLDS, NEG_INF, POS_INF, Interval, TernaryTruth, is_inf
from .lattice import AbstractDomain


class SignBits(IntFlag):
    BOTTOM = 0
    NEG = 1
    ZERO = 2
    POS = 4
    NON_POS = NEG | ZERO
    NON_NEG = ZERO | POS
    NON_ZERO = NEG | POS
    TOP = NEG | ZERO | POS


@dataclass(frozen=True, slots=True)
class SignDomain(AbstractDomain["SignDomain"]):
    """Exact 3-atom sign lattice covering Bottom, Zero, Pos, Neg, NonZero, NonNeg, NonPos, Top."""

    bits: SignBits

    @classmethod
    def bottom(cls) -> SignDomain:
        return cls(SignBits.BOTTOM)

    @classmethod
    def top(cls) -> SignDomain:
        return cls(SignBits.TOP)

    @classmethod
    def zero(cls) -> SignDomain:
        return cls(SignBits.ZERO)

    @classmethod
    def pos(cls) -> SignDomain:
        return cls(SignBits.POS)

    @classmethod
    def negative(cls) -> SignDomain:
        return cls(SignBits.NEG)

    @classmethod
    def non_zero(cls) -> SignDomain:
        return cls(SignBits.NON_ZERO)

    @classmethod
    def non_neg(cls) -> SignDomain:
        return cls(SignBits.NON_NEG)

    @classmethod
    def non_pos(cls) -> SignDomain:
        return cls(SignBits.NON_POS)

    @classmethod
    def from_const(cls, val: int) -> SignDomain:
        if val < 0:
            return cls(SignBits.NEG)
        if val > 0:
            return cls(SignBits.POS)
        return cls(SignBits.ZERO)

    @classmethod
    def from_interval(cls, iv: Interval) -> SignDomain:
        if iv.is_bottom():
            return cls.bottom()
        b = SignBits.BOTTOM
        if iv.lo < 0:
            b |= SignBits.NEG
        if iv.contains(0):
            b |= SignBits.ZERO
        if iv.hi > 0:
            b |= SignBits.POS
        return cls(b)

    def is_bottom(self) -> bool:
        return self.bits == SignBits.BOTTOM

    def is_top(self) -> bool:
        return self.bits == SignBits.TOP

    def may_be_zero(self) -> bool:
        return bool(self.bits & SignBits.ZERO)

    def must_be_zero(self) -> bool:
        return self.bits == SignBits.ZERO

    def must_be_non_zero(self) -> bool:
        return not self.is_bottom() and not self.may_be_zero()

    def leq(self, other: SignDomain) -> bool:
        return (self.bits & ~other.bits) == 0

    def join(self, other: SignDomain) -> SignDomain:
        return SignDomain(self.bits | other.bits)

    def meet(self, other: SignDomain) -> SignDomain:
        return SignDomain(self.bits & other.bits)

    def widen(self, other: SignDomain) -> SignDomain:
        return self.join(other)

    def narrow(self, other: SignDomain) -> SignDomain:
        return self.meet(other)

    def neg(self) -> SignDomain:
        if self.is_bottom():
            return self
        res = SignBits.BOTTOM
        if self.bits & SignBits.NEG:
            res |= SignBits.POS
        if self.bits & SignBits.ZERO:
            res |= SignBits.ZERO
        if self.bits & SignBits.POS:
            res |= SignBits.NEG
        return SignDomain(res)

    def add(self, other: SignDomain) -> SignDomain:
        if self.is_bottom() or other.is_bottom():
            return SignDomain.bottom()
        res = SignBits.BOTTOM
        for a in (SignBits.NEG, SignBits.ZERO, SignBits.POS):
            if not (self.bits & a):
                continue
            for b in (SignBits.NEG, SignBits.ZERO, SignBits.POS):
                if not (other.bits & b):
                    continue
                if a == SignBits.ZERO:
                    res |= b
                elif b == SignBits.ZERO:
                    res |= a
                elif a == b:
                    res |= a
                else:
                    res |= SignBits.TOP
        return SignDomain(res)

    def sub(self, other: SignDomain) -> SignDomain:
        return self.add(other.neg())

    def mul(self, other: SignDomain) -> SignDomain:
        if self.is_bottom() or other.is_bottom():
            return SignDomain.bottom()
        res = SignBits.BOTTOM
        for a in (SignBits.NEG, SignBits.ZERO, SignBits.POS):
            if not (self.bits & a):
                continue
            for b in (SignBits.NEG, SignBits.ZERO, SignBits.POS):
                if not (other.bits & b):
                    continue
                if a == SignBits.ZERO or b == SignBits.ZERO:
                    res |= SignBits.ZERO
                elif a == b:
                    res |= SignBits.POS
                else:
                    res |= SignBits.NEG
        return SignDomain(res)

    def sdiv(self, other: SignDomain) -> SignDomain:
        if self.is_bottom() or other.is_bottom():
            return SignDomain.bottom()
        if other.bits == SignBits.ZERO:
            return SignDomain.bottom()
        res = SignBits.BOTTOM
        for a in (SignBits.NEG, SignBits.ZERO, SignBits.POS):
            if not (self.bits & a):
                continue
            for b in (SignBits.NEG, SignBits.POS):
                if not (other.bits & b):
                    continue
                if a == SignBits.ZERO:
                    res |= SignBits.ZERO
                elif a == b:
                    # Truncation toward zero can yield 0 or POS
                    res |= SignBits.ZERO | SignBits.POS
                else:
                    res |= SignBits.ZERO | SignBits.NEG
        return SignDomain(res)

    def to_interval(self) -> Interval:
        if self.is_bottom():
            return Interval.bottom()
        if self.bits == SignBits.ZERO:
            return Interval.const(0)
        if self.bits == SignBits.POS:
            return Interval(1, POS_INF)
        if self.bits == SignBits.NEG:
            return Interval(NEG_INF, -1)
        if self.bits == SignBits.NON_NEG:
            return Interval(0, POS_INF)
        if self.bits == SignBits.NON_POS:
            return Interval(NEG_INF, 0)
        return Interval.top()

    def __str__(self) -> str:
        names = {
            SignBits.BOTTOM: "Bottom",
            SignBits.NEG: "Neg(<0)",
            SignBits.ZERO: "Zero(0)",
            SignBits.POS: "Pos(>0)",
            SignBits.NON_POS: "NonPos(<=0)",
            SignBits.NON_NEG: "NonNeg(>=0)",
            SignBits.NON_ZERO: "NonZero(!=0)",
            SignBits.TOP: "Top",
        }
        return names.get(self.bits, f"Sign({int(self.bits)})")


@dataclass(frozen=True, slots=True)
class BitmaskDomain(AbstractDomain["BitmaskDomain"]):
    """Tri-state known-bits domain tracking must-be-0 (``zeros``) and must-be-1 (``ones``) bits."""

    zeros: int
    ones: int
    bit_width: int = 64
    _is_bot: bool = False

    def __post_init__(self) -> None:
        w = max(1, int(self.bit_width))
        object.__setattr__(self, "bit_width", w)
        if self._is_bot:
            object.__setattr__(self, "zeros", 0)
            object.__setattr__(self, "ones", 0)
            return
        mask = (1 << w) - 1
        z = int(self.zeros) & mask
        o = int(self.ones) & mask
        if (z & o) != 0:
            object.__setattr__(self, "_is_bot", True)
            object.__setattr__(self, "zeros", 0)
            object.__setattr__(self, "ones", 0)
            return
        object.__setattr__(self, "zeros", z)
        object.__setattr__(self, "ones", o)

    @property
    def mask(self) -> int:
        return (1 << self.bit_width) - 1

    @property
    def unknown(self) -> int:
        if self._is_bot:
            return 0
        return self.mask & ~(self.zeros | self.ones)

    @classmethod
    def bottom(cls, bit_width: int = 64) -> BitmaskDomain:
        return cls(0, 0, bit_width=bit_width, _is_bot=True)

    @classmethod
    def top(cls, bit_width: int = 64) -> BitmaskDomain:
        return cls(0, 0, bit_width=bit_width, _is_bot=False)

    @classmethod
    def const(cls, value: int, bit_width: int = 64) -> BitmaskDomain:
        mask = (1 << bit_width) - 1
        v = int(value) & mask
        return cls((~v) & mask, v, bit_width=bit_width)

    @classmethod
    def from_type(cls, ir_type: Type) -> BitmaskDomain:
        if isinstance(ir_type, BoolType):
            return cls(((1 << 64) - 1) ^ 1, 0, bit_width=64)
        if isinstance(ir_type, IntType):
            return cls.top(bit_width=ir_type.bit_width)
        return cls.top(bit_width=64)

    def is_bottom(self) -> bool:
        return self._is_bot

    def is_top(self) -> bool:
        return (not self._is_bot) and self.zeros == 0 and self.ones == 0

    def is_constant(self) -> bool:
        return (not self._is_bot) and ((self.zeros | self.ones) == self.mask)

    def constant_value(self, signed: bool = False) -> Optional[int]:
        if not self.is_constant():
            return None
        v = self.ones
        if signed and (v & (1 << (self.bit_width - 1))):
            return v - (1 << self.bit_width)
        return v

    def is_non_zero(self) -> bool:
        return (not self._is_bot) and (self.ones != 0)

    def is_zero(self) -> bool:
        return (not self._is_bot) and (self.zeros == self.mask)

    def sign_bit_is_zero(self) -> bool:
        return (not self._is_bot) and bool(self.zeros & (1 << (self.bit_width - 1)))

    def sign_bit_is_one(self) -> bool:
        return (not self._is_bot) and bool(self.ones & (1 << (self.bit_width - 1)))

    def min_unsigned(self) -> int:
        return self.ones

    def max_unsigned(self) -> int:
        return (~self.zeros) & self.mask

    def min_signed(self) -> int:
        sign_bit = 1 << (self.bit_width - 1)
        if self.sign_bit_is_zero():
            return self.ones
        low = self.ones & ~sign_bit
        return low - sign_bit

    def max_signed(self) -> int:
        sign_bit = 1 << (self.bit_width - 1)
        if self.sign_bit_is_one():
            return ((~self.zeros) & self.mask) - (1 << self.bit_width)
        return (~self.zeros) & (sign_bit - 1)

    def leq(self, other: BitmaskDomain) -> bool:
        if self._is_bot or other.is_top():
            return True
        if other._is_bot or self.is_top():
            return False
        o = other.resize(self.bit_width)
        return ((o.zeros & ~self.zeros) == 0) and ((o.ones & ~self.ones) == 0)

    def join(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot:
            return other
        if other._is_bot:
            return self
        w = max(self.bit_width, other.bit_width)
        a = self.resize(w)
        b = other.resize(w)
        return BitmaskDomain(a.zeros & b.zeros, a.ones & b.ones, bit_width=w)

    def meet(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        w = max(self.bit_width, other.bit_width)
        a = self.resize(w)
        b = other.resize(w)
        return BitmaskDomain(a.zeros | b.zeros, a.ones | b.ones, bit_width=w)

    def widen(self, other: BitmaskDomain) -> BitmaskDomain:
        # Finite height <= 2 * bit_width
        return self.join(other)

    def narrow(self, other: BitmaskDomain) -> BitmaskDomain:
        return self.meet(other)

    def resize(self, new_width: int, signed: bool = False) -> BitmaskDomain:
        if new_width == self.bit_width:
            return self
        if self._is_bot:
            return BitmaskDomain.bottom(new_width)
        if new_width < self.bit_width:
            mask = (1 << new_width) - 1
            return BitmaskDomain(self.zeros & mask, self.ones & mask, bit_width=new_width)
        if signed:
            return self.sext(new_width)
        return self.zext(new_width)

    def zext(self, dst_width: int) -> BitmaskDomain:
        if self._is_bot:
            return BitmaskDomain.bottom(dst_width)
        if dst_width <= self.bit_width:
            return self.resize(dst_width)
        high_zeros = ((1 << dst_width) - 1) ^ self.mask
        return BitmaskDomain(self.zeros | high_zeros, self.ones, bit_width=dst_width)

    def sext(self, dst_width: int) -> BitmaskDomain:
        if self._is_bot:
            return BitmaskDomain.bottom(dst_width)
        if dst_width <= self.bit_width:
            return self.resize(dst_width)
        ext_mask = ((1 << dst_width) - 1) ^ self.mask
        if self.sign_bit_is_zero():
            return BitmaskDomain(self.zeros | ext_mask, self.ones, bit_width=dst_width)
        if self.sign_bit_is_one():
            return BitmaskDomain(self.zeros, self.ones | ext_mask, bit_width=dst_width)
        return BitmaskDomain(self.zeros, self.ones, bit_width=dst_width)

    def trunc(self, dst_width: int) -> BitmaskDomain:
        return self.resize(dst_width)

    # ------------------------------------------------------------------
    # Sound Bit-Parallel Transformers
    # ------------------------------------------------------------------

    def bnot(self) -> BitmaskDomain:
        if self._is_bot:
            return self
        return BitmaskDomain(self.ones, self.zeros, bit_width=self.bit_width)

    def band(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        w = max(self.bit_width, other.bit_width)
        a, b = self.resize(w), other.resize(w)
        return BitmaskDomain(a.zeros | b.zeros, a.ones & b.ones, bit_width=w)

    def bor(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        w = max(self.bit_width, other.bit_width)
        a, b = self.resize(w), other.resize(w)
        return BitmaskDomain(a.zeros & b.zeros, a.ones | b.ones, bit_width=w)

    def bxor(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        w = max(self.bit_width, other.bit_width)
        a, b = self.resize(w), other.resize(w)
        z = (a.zeros & b.zeros) | (a.ones & b.ones)
        o = (a.zeros & b.ones) | (a.ones & b.zeros)
        return BitmaskDomain(z, o, bit_width=w)

    def _add_with_carry(self, other: BitmaskDomain, carry_in: int) -> BitmaskDomain:
        """Exact bit-parallel LLVM KnownBits addition/subtraction kernel."""
        w = max(self.bit_width, other.bit_width)
        a, b = self.resize(w), other.resize(w)
        mask = (1 << w) - 1
        a_min, a_max = a.ones, (~a.zeros) & mask
        b_min, b_max = b.ones, (~b.zeros) & mask

        carries_min = ((a_min + b_min + carry_in) ^ a_min ^ b_min) & mask
        carries_max = ((a_max + b_max + carry_in) ^ a_max ^ b_max) & mask
        carry_kb = BitmaskDomain((~carries_max) & mask, carries_min, bit_width=w)
        return a.bxor(b).bxor(carry_kb)

    def add(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        return self._add_with_carry(other, 0)

    def sub(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        return self._add_with_carry(other.bnot(), 1)

    def neg(self) -> BitmaskDomain:
        if self._is_bot:
            return self
        return BitmaskDomain.const(0, self.bit_width).sub(self)

    def shl_const(self, shift: int) -> BitmaskDomain:
        if self._is_bot:
            return self
        if shift < 0 or shift >= self.bit_width:
            return BitmaskDomain.top(self.bit_width)
        if shift == 0:
            return self
        low_zeros = (1 << shift) - 1
        z = ((self.zeros << shift) & self.mask) | low_zeros
        o = (self.ones << shift) & self.mask
        return BitmaskDomain(z, o, bit_width=self.bit_width)

    def lshr_const(self, shift: int) -> BitmaskDomain:
        if self._is_bot:
            return self
        if shift < 0 or shift >= self.bit_width:
            return BitmaskDomain.top(self.bit_width)
        if shift == 0:
            return self
        high_zeros = self.mask ^ ((1 << (self.bit_width - shift)) - 1)
        z = (self.zeros >> shift) | high_zeros
        o = self.ones >> shift
        return BitmaskDomain(z, o, bit_width=self.bit_width)

    def ashr_const(self, shift: int) -> BitmaskDomain:
        if self._is_bot:
            return self
        if shift < 0 or shift >= self.bit_width:
            return BitmaskDomain.top(self.bit_width)
        if shift == 0:
            return self
        high_mask = self.mask ^ ((1 << (self.bit_width - shift)) - 1)
        z = self.zeros >> shift
        o = self.ones >> shift
        if self.sign_bit_is_zero():
            z |= high_mask
        elif self.sign_bit_is_one():
            o |= high_mask
        return BitmaskDomain(z, o, bit_width=self.bit_width)

    def shl(self, shift_iv: Interval) -> BitmaskDomain:
        if self._is_bot or shift_iv.is_bottom():
            return BitmaskDomain.bottom(self.bit_width)
        s = shift_iv.singleton_value()
        if s is not None:
            return self.shl_const(s)
        valid = shift_iv.meet(Interval(0, self.bit_width - 1))
        if valid.is_bottom():
            return BitmaskDomain.top(self.bit_width)
        if valid.lo > 0:
            # At least valid.lo low bits must be zero
            low_zeros = (1 << min(int(valid.lo), self.bit_width)) - 1
            return BitmaskDomain(low_zeros, 0, bit_width=self.bit_width)
        return BitmaskDomain.top(self.bit_width)

    def lshr(self, shift_iv: Interval) -> BitmaskDomain:
        if self._is_bot or shift_iv.is_bottom():
            return BitmaskDomain.bottom(self.bit_width)
        s = shift_iv.singleton_value()
        if s is not None:
            return self.lshr_const(s)
        valid = shift_iv.meet(Interval(0, self.bit_width - 1))
        if valid.is_bottom() or valid.lo <= 0:
            return BitmaskDomain.top(self.bit_width)
        s_lo = min(int(valid.lo), self.bit_width)
        high_zeros = self.mask ^ ((1 << (self.bit_width - s_lo)) - 1)
        return BitmaskDomain(high_zeros, 0, bit_width=self.bit_width)

    def ashr(self, shift_iv: Interval) -> BitmaskDomain:
        if self._is_bot or shift_iv.is_bottom():
            return BitmaskDomain.bottom(self.bit_width)
        s = shift_iv.singleton_value()
        if s is not None:
            return self.ashr_const(s)
        return BitmaskDomain.top(self.bit_width)

    def mul(self, other: BitmaskDomain) -> BitmaskDomain:
        if self._is_bot or other._is_bot:
            return BitmaskDomain.bottom(max(self.bit_width, other.bit_width))
        w = max(self.bit_width, other.bit_width)
        a, b = self.resize(w), other.resize(w)
        # Shift-and-add across potentially-set bits of b
        acc = BitmaskDomain.const(0, w)
        b_possible = (~b.zeros) & a.mask
        for bit_i in range(w):
            if not ((b_possible >> bit_i) & 1):
                continue
            shifted = a.shl_const(bit_i)
            added = acc.add(shifted)
            if (b.ones >> bit_i) & 1:
                acc = added
            else:
                acc = acc.join(added)
            if acc.is_top():
                break
        return acc

    def format_bits(self, max_display: int = 16) -> str:
        if self._is_bot:
            return "Bottom"
        chars = []
        n = min(self.bit_width, max_display)
        for i in range(n - 1, -1, -1):
            if (self.zeros >> i) & 1:
                chars.append("0")
            elif (self.ones >> i) & 1:
                chars.append("1")
            else:
                chars.append("?")
        prefix = "..." if self.bit_width > max_display else ""
        return f"0b{prefix}{''.join(chars)}"

    def __str__(self) -> str:
        if self._is_bot:
            return "Bottom"
        if self.is_top():
            return f"Bits{self.bit_width}(?)"
        return self.format_bits()


def reduce_bitmask_sign_interval(
    bitmask: BitmaskDomain,
    sign: SignDomain,
    interval: Interval,
    signed: bool = True,
) -> Tuple[BitmaskDomain, SignDomain, Interval]:
    """Mutually reduce ``(BitmaskDomain, SignDomain, Interval)`` to a tight fixpoint."""
    if bitmask.is_bottom() or sign.is_bottom() or interval.is_bottom():
        w = bitmask.bit_width
        return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())

    w = bitmask.bit_width
    mask = bitmask.mask
    sign_bit = 1 << (w - 1)

    for _ in range(4):
        prev = (bitmask, sign, interval)

        # 1. Interval -> Sign
        sign = sign.meet(SignDomain.from_interval(interval))
        if sign.is_bottom():
            return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())

        # 2. Sign -> Interval
        interval = interval.meet(sign.to_interval())
        if interval.is_bottom():
            return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())

        # 3. Sign <-> Bitmask
        if sign.must_be_zero():
            bitmask = bitmask.meet(BitmaskDomain.const(0, w))
        elif bitmask.is_zero():
            sign = sign.meet(SignDomain.zero())
        elif bitmask.is_non_zero():
            sign = sign.meet(SignDomain.non_zero())

        if signed:
            if not (sign.bits & SignBits.NEG):
                bitmask = bitmask.meet(BitmaskDomain(sign_bit, 0, bit_width=w))
            elif sign.bits == SignBits.NEG:
                bitmask = bitmask.meet(BitmaskDomain(0, sign_bit, bit_width=w))
            if bitmask.sign_bit_is_zero():
                sign = sign.meet(SignDomain.non_neg())
            elif bitmask.sign_bit_is_one():
                sign = sign.meet(SignDomain.negative())

        if bitmask.is_bottom() or sign.is_bottom():
            return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())

        # 4. Bitmask -> Interval
        if signed:
            bm_iv = Interval(bitmask.min_signed(), bitmask.max_signed())
        else:
            bm_iv = Interval(bitmask.min_unsigned(), bitmask.max_unsigned())
        interval = interval.meet(bm_iv)
        if interval.is_bottom():
            return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())

        # 5. Interval -> Bitmask (common MSB prefix)
        if interval.is_bounded():
            lo_i = int(interval.lo)
            hi_i = int(interval.hi)
            if lo_i == hi_i:
                bitmask = bitmask.meet(BitmaskDomain.const(lo_i, w))
            elif not signed and 0 <= lo_i and hi_i <= mask:
                diff = lo_i ^ hi_i
                high_mask = mask ^ ((1 << diff.bit_length()) - 1) if diff > 0 else mask
                bitmask = bitmask.meet(
                    BitmaskDomain((~lo_i) & high_mask, lo_i & high_mask, bit_width=w)
                )
            elif signed:
                min_s = -(1 << (w - 1))
                max_s = (1 << (w - 1)) - 1
                if lo_i >= 0 and hi_i <= max_s:
                    diff = lo_i ^ hi_i
                    high_mask = mask ^ ((1 << diff.bit_length()) - 1) if diff > 0 else mask
                    bitmask = bitmask.meet(
                        BitmaskDomain((~lo_i) & high_mask, lo_i & high_mask, bit_width=w)
                    )
                elif hi_i < 0 and lo_i >= min_s:
                    lo_u = lo_i & mask
                    hi_u = hi_i & mask
                    diff = lo_u ^ hi_u
                    high_mask = mask ^ ((1 << diff.bit_length()) - 1) if diff > 0 else mask
                    bitmask = bitmask.meet(
                        BitmaskDomain((~lo_u) & high_mask, lo_u & high_mask, bit_width=w)
                    )

        if bitmask.is_bottom():
            return (BitmaskDomain.bottom(w), SignDomain.bottom(), Interval.bottom())
        if (bitmask, sign, interval) == prev:
            break

    return (bitmask, sign, interval)


@dataclass(frozen=True, slots=True)
class BitmaskSignInterval(AbstractDomain["BitmaskSignInterval"]):
    """Reduced product of ``BitmaskDomain x SignDomain x Interval``."""

    bitmask: BitmaskDomain
    sign: SignDomain
    interval: Interval
    signed: bool = True

    def __post_init__(self) -> None:
        bm, sg, iv = reduce_bitmask_sign_interval(
            self.bitmask, self.sign, self.interval, signed=self.signed
        )
        object.__setattr__(self, "bitmask", bm)
        object.__setattr__(self, "sign", sg)
        object.__setattr__(self, "interval", iv)

    @classmethod
    def bottom(cls, bit_width: int = 64, signed: bool = True) -> BitmaskSignInterval:
        return cls(
            BitmaskDomain.bottom(bit_width),
            SignDomain.bottom(),
            Interval.bottom(),
            signed=signed,
        )

    @classmethod
    def top(cls, bit_width: int = 64, signed: bool = True) -> BitmaskSignInterval:
        return cls(
            BitmaskDomain.top(bit_width),
            SignDomain.top(),
            Interval.top(),
            signed=signed,
        )

    @classmethod
    def const(cls, value: int, bit_width: int = 64, signed: bool = True) -> BitmaskSignInterval:
        return cls(
            BitmaskDomain.const(value, bit_width),
            SignDomain.from_const(value),
            Interval.const(value),
            signed=signed,
        )

    def is_bottom(self) -> bool:
        return self.interval.is_bottom()

    def is_top(self) -> bool:
        return self.bitmask.is_top() and self.sign.is_top() and self.interval.is_top()

    def leq(self, other: BitmaskSignInterval) -> bool:
        if self.is_bottom() or other.is_top():
            return True
        if other.is_bottom() or self.is_top():
            return False
        return (
            self.bitmask.leq(other.bitmask)
            and self.sign.leq(other.sign)
            and self.interval.leq(other.interval)
        )

    def join(self, other: BitmaskSignInterval) -> BitmaskSignInterval:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        return BitmaskSignInterval(
            self.bitmask.join(other.bitmask),
            self.sign.join(other.sign),
            self.interval.join(other.interval),
            signed=self.signed and other.signed,
        )

    def meet(self, other: BitmaskSignInterval) -> BitmaskSignInterval:
        if self.is_bottom() or other.is_bottom():
            return BitmaskSignInterval.bottom(self.bitmask.bit_width, self.signed)
        return BitmaskSignInterval(
            self.bitmask.meet(other.bitmask),
            self.sign.meet(other.sign),
            self.interval.meet(other.interval),
            signed=self.signed and other.signed,
        )

    def widen(self, other: BitmaskSignInterval) -> BitmaskSignInterval:
        return self.widen_with_thresholds(other, thresholds=())

    def widen_with_thresholds(
        self, other: BitmaskSignInterval, thresholds: Sequence[int] = DEFAULT_THRESHOLDS
    ) -> BitmaskSignInterval:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        # Avoid re-tightening interval back from bitmask during widening by joining bitmask/sign
        return BitmaskSignInterval(
            self.bitmask.widen(other.bitmask),
            self.sign.widen(other.sign),
            self.interval.widen_with_thresholds(other.interval, thresholds),
            signed=self.signed and other.signed,
        )

    def narrow(self, other: BitmaskSignInterval) -> BitmaskSignInterval:
        if self.is_bottom() or other.is_bottom():
            return BitmaskSignInterval.bottom(self.bitmask.bit_width, self.signed)
        return BitmaskSignInterval(
            self.bitmask.narrow(other.bitmask),
            self.sign.narrow(other.sign),
            self.interval.narrow(other.interval),
            signed=self.signed and other.signed,
        )

    def eval_is_zero(self) -> TernaryTruth:
        if self.is_bottom():
            return TernaryTruth.DEFINITELY_FALSE
        if self.sign.must_be_zero():
            return TernaryTruth.DEFINITELY_TRUE
        if self.sign.must_be_non_zero():
            return TernaryTruth.DEFINITELY_FALSE
        return TernaryTruth.MAYBE

    def refine_cmp(
        self, op: IROpcode, other: BitmaskSignInterval, truth: bool = True
    ) -> Tuple[BitmaskSignInterval, BitmaskSignInterval]:
        nl_iv, nr_iv = Interval.refine_cmp(op, self.interval, other.interval, truth=truth)
        if nl_iv.is_bottom() or nr_iv.is_bottom():
            b = BitmaskSignInterval.bottom(self.bitmask.bit_width, self.signed)
            return (b, b)
        eff_op = op if truth else Interval.negate_cmp_op(op)
        nl_bm, nr_bm = self.bitmask, other.bitmask
        nl_sg, nr_sg = self.sign, other.sign
        if eff_op == IROpcode.CMP_EQ:
            nl_bm = nr_bm = nl_bm.meet(nr_bm)
            nl_sg = nr_sg = nl_sg.meet(nr_sg)
        elif eff_op == IROpcode.CMP_NE:
            if nr_iv.is_singleton() and nr_iv.lo == 0:
                nl_sg = nl_sg.meet(SignDomain.non_zero())
            if nl_iv.is_singleton() and nl_iv.lo == 0:
                nr_sg = nr_sg.meet(SignDomain.non_zero())
        return (
            BitmaskSignInterval(nl_bm, nl_sg, nl_iv, signed=self.signed),
            BitmaskSignInterval(nr_bm, nr_sg, nr_iv, signed=other.signed),
        )

    def __str__(self) -> str:
        if self.is_bottom():
            return "Bottom"
        if self.bitmask.is_top():
            return f"{self.interval}"
        return f"{self.interval} | {self.sign} | {self.bitmask}"
