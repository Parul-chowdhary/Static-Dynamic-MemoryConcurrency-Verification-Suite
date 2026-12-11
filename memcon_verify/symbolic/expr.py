"""Hash-consed Symbolic Expression AST, Sort System, Constant Folding, and DAG Utilities.

Provides canonicalized (hash-consed) immutable AST nodes for:
- Booleans (`SymBool`)
- Fixed-width Bitvectors (`SymBV`)
- Unbounded Mathematical Integers (`SymInt`)
- Functional Arrays (`SymArray`)
- Uninterpreted Functions (`uf_app`)

All nodes are structurally interned in a weak-value table so structural equality
is O(1) pointer identity (`is`), Python `==` and `hash()` are safe for dicts/sets,
and common algebraic identities are folded eagerly during construction.
"""

from __future__ import annotations

import itertools
import weakref
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union


class SortKind(str, Enum):
    BOOL = "bool"
    BV = "bv"
    INT = "int"
    ARRAY = "array"
    UNINTERPRETED = "uninterpreted"


@dataclass(frozen=True, slots=True)
class Sort:
    """Base type descriptor for symbolic expressions."""

    kind: SortKind = field(init=False)

    def __str__(self) -> str:
        return self.kind.value


@dataclass(frozen=True, slots=True)
class BoolSort(Sort):
    kind: SortKind = field(default=SortKind.BOOL, init=False)

    def __str__(self) -> str:
        return "Bool"


@dataclass(frozen=True, slots=True)
class BVSort(Sort):
    width: int
    kind: SortKind = field(default=SortKind.BV, init=False)

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError(f"Bitvector width must be positive, got {self.width}")

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1

    @property
    def sign_bit(self) -> int:
        return 1 << (self.width - 1)

    def __str__(self) -> str:
        return f"BV{self.width}"


@dataclass(frozen=True, slots=True)
class IntSort(Sort):
    kind: SortKind = field(default=SortKind.INT, init=False)

    def __str__(self) -> str:
        return "Int"


@dataclass(frozen=True, slots=True)
class ArraySort(Sort):
    index_sort: Sort
    elem_sort: Sort
    kind: SortKind = field(default=SortKind.ARRAY, init=False)

    def __str__(self) -> str:
        return f"Array({self.index_sort} -> {self.elem_sort})"


@dataclass(frozen=True, slots=True)
class UninterpretedSort(Sort):
    name: str
    kind: SortKind = field(default=SortKind.UNINTERPRETED, init=False)

    def __str__(self) -> str:
        return self.name


BOOL_SORT = BoolSort()
INT_SORT = IntSort()
_BV_SORTS: Dict[int, BVSort] = {}
_ARRAY_SORTS: Dict[Tuple[Sort, Sort], ArraySort] = {}


def bv_sort(width: int) -> BVSort:
    """Return cached BVSort for the given bitwidth."""
    s = _BV_SORTS.get(width)
    if s is None:
        s = BVSort(width=width)
        _BV_SORTS[width] = s
    return s


def array_sort(index_sort: Sort, elem_sort: Sort) -> ArraySort:
    """Return cached ArraySort for (index_sort, elem_sort)."""
    key = (index_sort, elem_sort)
    s = _ARRAY_SORTS.get(key)
    if s is None:
        s = ArraySort(index_sort=index_sort, elem_sort=elem_sort)
        _ARRAY_SORTS[key] = s
    return s


# ---------------------------------------------------------------------------
# Exact Bitvector Concrete Semantics (shared single source of truth)
# ---------------------------------------------------------------------------


def mask_bv(value: int, width: int) -> int:
    """Normalize integer modulo 2^width."""
    return value & ((1 << width) - 1)


def to_signed(value: int, width: int) -> int:
    """Interpret unsigned width-bit integer as two's complement signed Python int."""
    masked = value & ((1 << width) - 1)
    sign = 1 << (width - 1)
    return masked - (1 << width) if (masked & sign) else masked


def bv_udiv_val(a: int, b: int, width: int) -> int:
    """SMT-LIB total unsigned division (division by zero returns all-ones)."""
    m = (1 << width) - 1
    ua = a & m
    ub = b & m
    if ub == 0:
        return m
    return (ua // ub) & m


def bv_urem_val(a: int, b: int, width: int) -> int:
    """SMT-LIB total unsigned remainder (remainder by zero returns dividend)."""
    m = (1 << width) - 1
    ua = a & m
    ub = b & m
    if ub == 0:
        return ua
    return (ua % ub) & m


def bv_sdiv_val(a: int, b: int, width: int) -> int:
    """C99/SMT-LIB signed division truncating toward zero."""
    m = (1 << width) - 1
    sa = to_signed(a, width)
    sb = to_signed(b, width)
    if sb == 0:
        return 1 if sa < 0 else m
    q = abs(sa) // abs(sb)
    if (sa < 0) ^ (sb < 0):
        q = -q
    return q & m


def bv_srem_val(a: int, b: int, width: int) -> int:
    """C99/SMT-LIB signed remainder matching truncating division (sign of dividend)."""
    m = (1 << width) - 1
    sa = to_signed(a, width)
    sb = to_signed(b, width)
    if sb == 0:
        return sa & m
    q = abs(sa) // abs(sb)
    if (sa < 0) ^ (sb < 0):
        q = -q
    return (sa - q * sb) & m


# ---------------------------------------------------------------------------
# AST Operators & Hash-Consed Expression Nodes
# ---------------------------------------------------------------------------


class ExprOp(str, Enum):
    # Leaves / Constants
    BOOL_CONST = "bool_const"
    BOOL_VAR = "bool_var"
    BV_CONST = "bv_const"
    BV_VAR = "bv_var"
    INT_CONST = "int_const"
    INT_VAR = "int_var"
    ARRAY_VAR = "array_var"
    CONST_ARRAY = "const_array"

    # Boolean
    LAND = "and"
    LOR = "or"
    LNOT = "not"
    IMPLIES = "=>"
    LXOR = "xor"
    IFF = "iff"

    # Polymorphic
    EQ = "="
    NEQ = "!="
    ITE = "ite"

    # Bitvector Arithmetic
    BV_ADD = "bvadd"
    BV_SUB = "bvsub"
    BV_MUL = "bvmul"
    BV_SDIV = "bvsdiv"
    BV_UDIV = "bvudiv"
    BV_SREM = "bvsrem"
    BV_UREM = "bvurem"
    BV_NEG = "bvneg"

    # Bitvector Bitwise & Shifts
    BV_AND = "bvand"
    BV_OR = "bvor"
    BV_XOR = "bvxor"
    BV_NOT = "bvnot"
    BV_SHL = "bvshl"
    BV_LSHR = "bvlshr"
    BV_ASHR = "bvashr"

    # Bitvector Width Manipulation
    BV_CONCAT = "concat"
    BV_EXTRACT = "extract"
    BV_ZEXT = "zero_extend"
    BV_SEXT = "sign_extend"

    # Bitvector Comparisons
    BV_ULT = "bvult"
    BV_ULE = "bvule"
    BV_SLT = "bvslt"
    BV_SLE = "bvsle"

    # Integer Linear Arithmetic
    INT_ADD = "int_add"
    INT_SUB = "int_sub"
    INT_MUL = "int_mul"
    INT_NEG = "int_neg"
    INT_LT = "int_lt"
    INT_LE = "int_le"

    # Arrays & Uninterpreted Functions
    SELECT = "select"
    STORE = "store"
    UF_APP = "uf_app"


_VAR_OPS = frozenset({ExprOp.BOOL_VAR, ExprOp.BV_VAR, ExprOp.INT_VAR, ExprOp.ARRAY_VAR})
_CONST_OPS = frozenset({ExprOp.BOOL_CONST, ExprOp.BV_CONST, ExprOp.INT_CONST})
_COMMUTATIVE_OPS = frozenset(
    {
        ExprOp.LAND,
        ExprOp.LOR,
        ExprOp.LXOR,
        ExprOp.IFF,
        ExprOp.EQ,
        ExprOp.NEQ,
        ExprOp.BV_ADD,
        ExprOp.BV_MUL,
        ExprOp.BV_AND,
        ExprOp.BV_OR,
        ExprOp.BV_XOR,
        ExprOp.INT_ADD,
        ExprOp.INT_MUL,
    }
)


class SymExpr:
    """Hash-consed immutable base node for all symbolic expressions."""

    __slots__ = ("op", "sort", "children", "payload", "node_id", "_hash", "__weakref__")

    op: ExprOp
    sort: Sort
    children: Tuple[SymExpr, ...]
    payload: Any
    node_id: int
    _hash: int

    def __init__(
        self,
        op: ExprOp,
        sort: Sort,
        children: Tuple[SymExpr, ...],
        payload: Any,
        node_id: int,
        precomputed_hash: int,
    ) -> None:
        self.op = op
        self.sort = sort
        self.children = children
        self.payload = payload
        self.node_id = node_id
        self._hash = precomputed_hash

    def __eq__(self, other: object) -> bool:
        return self is other

    def __ne__(self, other: object) -> bool:
        return self is not other

    def __hash__(self) -> int:
        return self._hash

    def __bool__(self) -> bool:
        raise TypeError(
            "Symbolic expressions cannot be cast to Python bool; "
            "use eq()/neq() or SMTSolver.check_sat()."
        )

    @property
    def is_const(self) -> bool:
        return self.op in _CONST_OPS

    @property
    def is_var(self) -> bool:
        return self.op in _VAR_OPS

    @property
    def width(self) -> int:
        if isinstance(self.sort, BVSort):
            return self.sort.width
        raise TypeError(f"Expression of sort {self.sort} has no bitwidth")

    def eq(self, other: Union[SymExpr, int, bool]) -> SymBool:
        return eq(self, other)

    def neq(self, other: Union[SymExpr, int, bool]) -> SymBool:
        return neq(self, other)

    def __str__(self) -> str:
        return format_expr(self)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({format_expr(self)})"


class SymBool(SymExpr):
    """Symbolic Boolean expression."""

    __slots__ = ()

    @property
    def is_true(self) -> bool:
        return self.op == ExprOp.BOOL_CONST and self.payload is True

    @property
    def is_false(self) -> bool:
        return self.op == ExprOp.BOOL_CONST and self.payload is False

    def __and__(self, other: Union[SymBool, bool]) -> SymBool:
        return land(self, other)

    def __rand__(self, other: Union[SymBool, bool]) -> SymBool:
        return land(other, self)

    def __or__(self, other: Union[SymBool, bool]) -> SymBool:
        return lor(self, other)

    def __ror__(self, other: Union[SymBool, bool]) -> SymBool:
        return lor(other, self)

    def __xor__(self, other: Union[SymBool, bool]) -> SymBool:
        return lxor(self, other)

    def __rxor__(self, other: Union[SymBool, bool]) -> SymBool:
        return lxor(other, self)

    def __invert__(self) -> SymBool:
        return lnot(self)

    def implies(self, other: Union[SymBool, bool]) -> SymBool:
        return implies(self, other)


class SymBV(SymExpr):
    """Symbolic fixed-width Bitvector expression."""

    __slots__ = ()

    @property
    def bv_value(self) -> Optional[int]:
        if self.op == ExprOp.BV_CONST:
            return int(self.payload)
        return None

    @property
    def signed_value(self) -> Optional[int]:
        if self.op == ExprOp.BV_CONST:
            return to_signed(int(self.payload), self.width)
        return None

    def __add__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_add(self, other)

    def __radd__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_add(other, self)

    def __sub__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_sub(self, other)

    def __rsub__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_sub(other, self)

    def __mul__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_mul(self, other)

    def __rmul__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_mul(other, self)

    def __and__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_and(self, other)

    def __rand__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_and(other, self)

    def __or__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_or(self, other)

    def __ror__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_or(other, self)

    def __xor__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_xor(self, other)

    def __rxor__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_xor(other, self)

    def __invert__(self) -> SymBV:
        return bv_not(self)

    def __neg__(self) -> SymBV:
        return bv_neg(self)

    def __lshift__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_shl(self, other)

    def __rshift__(self, other: Union[SymBV, int]) -> SymBV:
        return bv_lshr(self, other)

    def __lt__(self, other: Union[SymBV, int]) -> SymBool:
        return bv_slt(self, other)

    def __le__(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sle(self, other)

    def __gt__(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sgt(self, other)

    def __ge__(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sge(self, other)

    def ult(self, other: Union[SymBV, int]) -> SymBool:
        return bv_ult(self, other)

    def ule(self, other: Union[SymBV, int]) -> SymBool:
        return bv_ule(self, other)

    def ugt(self, other: Union[SymBV, int]) -> SymBool:
        return bv_ugt(self, other)

    def uge(self, other: Union[SymBV, int]) -> SymBool:
        return bv_uge(self, other)

    def slt(self, other: Union[SymBV, int]) -> SymBool:
        return bv_slt(self, other)

    def sle(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sle(self, other)

    def sgt(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sgt(self, other)

    def sge(self, other: Union[SymBV, int]) -> SymBool:
        return bv_sge(self, other)

    def udiv(self, other: Union[SymBV, int]) -> SymBV:
        return bv_udiv(self, other)

    def urem(self, other: Union[SymBV, int]) -> SymBV:
        return bv_urem(self, other)

    def sdiv(self, other: Union[SymBV, int]) -> SymBV:
        return bv_sdiv(self, other)

    def srem(self, other: Union[SymBV, int]) -> SymBV:
        return bv_srem(self, other)

    def lshr(self, other: Union[SymBV, int]) -> SymBV:
        return bv_lshr(self, other)

    def ashr(self, other: Union[SymBV, int]) -> SymBV:
        return bv_ashr(self, other)

    def extract(self, hi: int, lo: int) -> SymBV:
        return bv_extract(self, hi, lo)

    def zext(self, target_width: int) -> SymBV:
        return bv_zext(self, target_width)

    def sext(self, target_width: int) -> SymBV:
        return bv_sext(self, target_width)

    def concat(self, low: SymBV) -> SymBV:
        return bv_concat(self, low)


class SymInt(SymExpr):
    """Symbolic unbounded mathematical integer expression (for LIA)."""

    __slots__ = ()

    @property
    def int_value(self) -> Optional[int]:
        if self.op == ExprOp.INT_CONST:
            return int(self.payload)
        return None

    def __add__(self, other: Union[SymInt, int]) -> SymInt:
        return int_add(self, other)

    def __radd__(self, other: Union[SymInt, int]) -> SymInt:
        return int_add(other, self)

    def __sub__(self, other: Union[SymInt, int]) -> SymInt:
        return int_sub(self, other)

    def __rsub__(self, other: Union[SymInt, int]) -> SymInt:
        return int_sub(other, self)

    def __mul__(self, other: Union[SymInt, int]) -> SymInt:
        return int_mul(self, other)

    def __rmul__(self, other: Union[SymInt, int]) -> SymInt:
        return int_mul(other, self)

    def __neg__(self) -> SymInt:
        return int_neg(self)

    def __lt__(self, other: Union[SymInt, int]) -> SymBool:
        return int_lt(self, other)

    def __le__(self, other: Union[SymInt, int]) -> SymBool:
        return int_le(self, other)

    def __gt__(self, other: Union[SymInt, int]) -> SymBool:
        return int_gt(self, other)

    def __ge__(self, other: Union[SymInt, int]) -> SymBool:
        return int_ge(self, other)


class SymArray(SymExpr):
    """Symbolic functional array expression."""

    __slots__ = ()

    @property
    def index_sort(self) -> Sort:
        assert isinstance(self.sort, ArraySort)
        return self.sort.index_sort

    @property
    def elem_sort(self) -> Sort:
        assert isinstance(self.sort, ArraySort)
        return self.sort.elem_sort

    def select(self, index: Union[SymExpr, int, bool]) -> SymExpr:
        return select(self, index)

    def store(self, index: Union[SymExpr, int, bool], value: Union[SymExpr, int, bool]) -> SymArray:
        return store(self, index, value)

    def __getitem__(self, index: Union[SymExpr, int, bool]) -> SymExpr:
        return select(self, index)


# ---------------------------------------------------------------------------
# Hash-Consing Table & Interning Core
# ---------------------------------------------------------------------------

_NODE_POOL: weakref.WeakValueDictionary[Tuple[Any, ...], SymExpr] = weakref.WeakValueDictionary()
_NEXT_ID = itertools.count(1)
_PINNED_CONSTS: List[SymExpr] = []


def _cls_for_sort(sort: Sort) -> type[SymExpr]:
    if sort.kind == SortKind.BOOL:
        return SymBool
    if sort.kind == SortKind.BV:
        return SymBV
    if sort.kind == SortKind.INT:
        return SymInt
    if sort.kind == SortKind.ARRAY:
        return SymArray
    return SymExpr


def _intern(
    op: ExprOp,
    sort: Sort,
    children: Tuple[SymExpr, ...] = (),
    payload: Any = None,
    pin: bool = False,
) -> Any:
    key = (op, sort, tuple(c.node_id for c in children), payload)
    existing = _NODE_POOL.get(key)
    if existing is not None:
        return existing
    nid = next(_NEXT_ID)
    h = hash(key)
    cls = _cls_for_sort(sort)
    node = cls(op, sort, children, payload, nid, h)
    _NODE_POOL[key] = node
    if pin:
        _PINNED_CONSTS.append(node)
    return node


def _order_pair(a: SymExpr, b: SymExpr) -> Tuple[SymExpr, SymExpr]:
    """Canonical operand order for commutative operators (non-const first, then by node_id)."""
    ak = (1 if a.is_const else 0, a.node_id)
    bk = (1 if b.is_const else 0, b.node_id)
    return (a, b) if ak <= bk else (b, a)


def _coerce_bool(val: Union[SymBool, bool]) -> SymBool:
    if isinstance(val, bool):
        return bool_const(val)
    if isinstance(val, SymBool):
        return val
    raise TypeError(f"Expected SymBool or bool, got {type(val).__name__}")


def _coerce_bv(val: Union[SymBV, int], width: int) -> SymBV:
    if isinstance(val, bool):
        return bv_const(1 if val else 0, width)
    if isinstance(val, int):
        return bv_const(val, width)
    if isinstance(val, SymBV):
        if val.width != width:
            raise ValueError(f"Bitvector width mismatch: expected {width}, got {val.width}")
        return val
    raise TypeError(f"Expected SymBV or int of width {width}, got {type(val).__name__}")


def _coerce_bv_pair(
    a: Union[SymBV, int], b: Union[SymBV, int]
) -> Tuple[SymBV, SymBV, int]:
    if isinstance(a, SymBV) and isinstance(b, SymBV):
        if a.width != b.width:
            raise ValueError(f"Bitvector width mismatch: {a.width} vs {b.width}")
        return a, b, a.width
    if isinstance(a, SymBV):
        return a, _coerce_bv(b, a.width), a.width
    if isinstance(b, SymBV):
        return _coerce_bv(a, b.width), b, b.width
    raise TypeError("At least one operand must be a SymBV")


def _coerce_int(val: Union[SymInt, int]) -> SymInt:
    if isinstance(val, int) and not isinstance(val, bool):
        return int_const(val)
    if isinstance(val, SymInt):
        return val
    raise TypeError(f"Expected SymInt or int, got {type(val).__name__}")


def _coerce_int_pair(a: Union[SymInt, int], b: Union[SymInt, int]) -> Tuple[SymInt, SymInt]:
    return _coerce_int(a), _coerce_int(b)


def _coerce_to_sort(val: Union[SymExpr, int, bool], sort: Sort) -> SymExpr:
    if isinstance(val, SymExpr):
        if val.sort != sort:
            raise ValueError(f"Sort mismatch: expected {sort}, got {val.sort}")
        return val
    if sort.kind == SortKind.BOOL and isinstance(val, bool):
        return bool_const(val)
    if isinstance(sort, BVSort) and isinstance(val, int):
        return bv_const(val, sort.width)
    if sort.kind == SortKind.INT and isinstance(val, int) and not isinstance(val, bool):
        return int_const(val)
    raise TypeError(f"Cannot coerce {val!r} to sort {sort}")


# ---------------------------------------------------------------------------
# Public Constructors: Constants & Variables
# ---------------------------------------------------------------------------


def bool_const(value: bool) -> SymBool:
    return _TRUE if value else _FALSE


def bool_var(name: str) -> SymBool:
    return _intern(ExprOp.BOOL_VAR, BOOL_SORT, (), name)


def bv_const(value: int, width: int) -> SymBV:
    sort = bv_sort(width)
    masked = value & sort.mask
    return _intern(ExprOp.BV_CONST, sort, (), masked, pin=(masked in (0, 1)))


def bv_var(name: str, width: int) -> SymBV:
    return _intern(ExprOp.BV_VAR, bv_sort(width), (), name)


def int_const(value: int) -> SymInt:
    return _intern(ExprOp.INT_CONST, INT_SORT, (), int(value), pin=(value in (0, 1, -1)))


def int_var(name: str) -> SymInt:
    return _intern(ExprOp.INT_VAR, INT_SORT, (), name)


def array_var(name: str, index_sort: Sort, elem_sort: Sort) -> SymArray:
    return _intern(ExprOp.ARRAY_VAR, array_sort(index_sort, elem_sort), (), name)


def const_array(index_sort: Sort, default_val: SymExpr) -> SymArray:
    return _intern(
        ExprOp.CONST_ARRAY,
        array_sort(index_sort, default_val.sort),
        (default_val,),
        None,
    )


def uf_app(func_name: str, args: Sequence[SymExpr], return_sort: Sort) -> SymExpr:
    """Construct an uninterpreted function application node."""
    arg_tup = tuple(args)
    return _intern(ExprOp.UF_APP, return_sort, arg_tup, func_name)


_TRUE: SymBool = _intern(ExprOp.BOOL_CONST, BOOL_SORT, (), True, pin=True)
_FALSE: SymBool = _intern(ExprOp.BOOL_CONST, BOOL_SORT, (), False, pin=True)
TRUE = _TRUE
FALSE = _FALSE


# ---------------------------------------------------------------------------
# Boolean Constructors
# ---------------------------------------------------------------------------


def lnot(expr: Union[SymBool, bool]) -> SymBool:
    b = _coerce_bool(expr)
    if b.is_true:
        return _FALSE
    if b.is_false:
        return _TRUE
    if b.op == ExprOp.LNOT:
        assert isinstance(b.children[0], SymBool)
        return b.children[0]
    if b.op == ExprOp.EQ:
        return neq(b.children[0], b.children[1])
    if b.op == ExprOp.NEQ:
        return eq(b.children[0], b.children[1])
    return _intern(ExprOp.LNOT, BOOL_SORT, (b,))


def land(*args: Union[SymBool, bool]) -> SymBool:
    """N-ary or binary logical AND with flattening, absorption, and complement folding."""
    if not args:
        return _TRUE
    flat: List[SymBool] = []
    seen: Set[int] = set()
    stack: List[Union[SymBool, bool]] = list(reversed(args))
    while stack:
        item = _coerce_bool(stack.pop())
        if item.is_false:
            return _FALSE
        if item.is_true:
            continue
        if item.op == ExprOp.LAND:
            for c in reversed(item.children):
                stack.append(c)  # type: ignore[arg-type]
            continue
        if item.node_id not in seen:
            seen.add(item.node_id)
            flat.append(item)

    if not flat:
        return _TRUE
    for x in flat:
        if x.op == ExprOp.LNOT and x.children[0].node_id in seen:
            return _FALSE
    if len(flat) == 1:
        return flat[0]
    flat.sort(key=lambda c: c.node_id)
    return _intern(ExprOp.LAND, BOOL_SORT, tuple(flat))


def lor(*args: Union[SymBool, bool]) -> SymBool:
    """N-ary or binary logical OR with flattening, absorption, and complement folding."""
    if not args:
        return _FALSE
    flat: List[SymBool] = []
    seen: Set[int] = set()
    stack: List[Union[SymBool, bool]] = list(reversed(args))
    while stack:
        item = _coerce_bool(stack.pop())
        if item.is_true:
            return _TRUE
        if item.is_false:
            continue
        if item.op == ExprOp.LOR:
            for c in reversed(item.children):
                stack.append(c)  # type: ignore[arg-type]
            continue
        if item.node_id not in seen:
            seen.add(item.node_id)
            flat.append(item)

    if not flat:
        return _FALSE
    for x in flat:
        if x.op == ExprOp.LNOT and x.children[0].node_id in seen:
            return _TRUE
    if len(flat) == 1:
        return flat[0]
    flat.sort(key=lambda c: c.node_id)
    return _intern(ExprOp.LOR, BOOL_SORT, tuple(flat))


def implies(lhs: Union[SymBool, bool], rhs: Union[SymBool, bool]) -> SymBool:
    a = _coerce_bool(lhs)
    b = _coerce_bool(rhs)
    if a.is_false or b.is_true or a is b:
        return _TRUE
    if a.is_true:
        return b
    if b.is_false:
        return lnot(a)
    return _intern(ExprOp.IMPLIES, BOOL_SORT, (a, b))


def lxor(lhs: Union[SymBool, bool], rhs: Union[SymBool, bool]) -> SymBool:
    a = _coerce_bool(lhs)
    b = _coerce_bool(rhs)
    if a.is_false:
        return b
    if b.is_false:
        return a
    if a.is_true:
        return lnot(b)
    if b.is_true:
        return lnot(a)
    if a is b:
        return _FALSE
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    return _intern(ExprOp.LXOR, BOOL_SORT, (a, b))


def iff(lhs: Union[SymBool, bool], rhs: Union[SymBool, bool]) -> SymBool:
    return eq(_coerce_bool(lhs), _coerce_bool(rhs))


# ---------------------------------------------------------------------------
# Polymorphic Equality & If-Then-Else
# ---------------------------------------------------------------------------


def eq(lhs: Union[SymExpr, int, bool], rhs: Union[SymExpr, int, bool]) -> SymBool:
    """Symbolic equality over any matching sort (with scalar literal coercion)."""
    if isinstance(lhs, SymExpr) and not isinstance(rhs, SymExpr):
        rhs = _coerce_to_sort(rhs, lhs.sort)
    elif isinstance(rhs, SymExpr) and not isinstance(lhs, SymExpr):
        lhs = _coerce_to_sort(lhs, rhs.sort)
    elif not isinstance(lhs, SymExpr) or not isinstance(rhs, SymExpr):
        if isinstance(lhs, bool) and isinstance(rhs, bool):
            return bool_const(lhs == rhs)
        raise TypeError(f"At least one operand to eq() must be a SymExpr, got {type(lhs)}, {type(rhs)}")

    if lhs.sort != rhs.sort:
        raise ValueError(f"Sort mismatch in eq(): {lhs.sort} vs {rhs.sort}")
    if lhs is rhs:
        return _TRUE
    if lhs.is_const and rhs.is_const:
        return bool_const(lhs.payload == rhs.payload)
    if lhs.sort == BOOL_SORT:
        assert isinstance(lhs, SymBool) and isinstance(rhs, SymBool)
        if lhs.is_true:
            return rhs
        if rhs.is_true:
            return lhs
        if lhs.is_false:
            return lnot(rhs)
        if rhs.is_false:
            return lnot(lhs)
        if (lhs.op == ExprOp.LNOT and lhs.children[0] is rhs) or (
            rhs.op == ExprOp.LNOT and rhs.children[0] is lhs
        ):
            return _FALSE
    a, b = _order_pair(lhs, rhs)
    return _intern(ExprOp.EQ, BOOL_SORT, (a, b))


def neq(lhs: Union[SymExpr, int, bool], rhs: Union[SymExpr, int, bool]) -> SymBool:
    """Symbolic disequality."""
    res = eq(lhs, rhs)
    if res.is_true:
        return _FALSE
    if res.is_false:
        return _TRUE
    if res.op == ExprOp.EQ:
        return _intern(ExprOp.NEQ, BOOL_SORT, res.children)
    return lnot(res)


def ite(
    cond: Union[SymBool, bool],
    then_expr: Union[SymExpr, int, bool],
    else_expr: Union[SymExpr, int, bool],
) -> SymExpr:
    """If-then-else expression over any matching sort."""
    c = _coerce_bool(cond)
    if isinstance(then_expr, SymExpr) and not isinstance(else_expr, SymExpr):
        else_expr = _coerce_to_sort(else_expr, then_expr.sort)
    elif isinstance(else_expr, SymExpr) and not isinstance(then_expr, SymExpr):
        then_expr = _coerce_to_sort(then_expr, else_expr.sort)
    elif not isinstance(then_expr, SymExpr) or not isinstance(else_expr, SymExpr):
        if isinstance(then_expr, bool) and isinstance(else_expr, bool):
            then_expr = bool_const(then_expr)
            else_expr = bool_const(else_expr)
        else:
            raise TypeError("ite() branches must have resolvable SymExpr sort")

    if then_expr.sort != else_expr.sort:
        raise ValueError(f"ite() branch sort mismatch: {then_expr.sort} vs {else_expr.sort}")
    if c.is_true:
        return then_expr
    if c.is_false:
        return else_expr
    if then_expr is else_expr:
        return then_expr
    if c.op == ExprOp.LNOT:
        return ite(c.children[0], else_expr, then_expr)  # type: ignore[arg-type]
    if then_expr.sort == BOOL_SORT:
        assert isinstance(then_expr, SymBool) and isinstance(else_expr, SymBool)
        if then_expr.is_true and else_expr.is_false:
            return c
        if then_expr.is_false and else_expr.is_true:
            return lnot(c)
        if then_expr.is_true:
            return lor(c, else_expr)
        if else_expr.is_false:
            return land(c, then_expr)
        if else_expr.is_true:
            return lor(lnot(c), then_expr)
        if then_expr.is_false:
            return land(lnot(c), else_expr)
    return _intern(ExprOp.ITE, then_expr.sort, (c, then_expr, else_expr))


# ---------------------------------------------------------------------------
# Bitvector Constructors & Algebraic Simplifiers
# ---------------------------------------------------------------------------


def bv_neg(expr: SymBV) -> SymBV:
    if not isinstance(expr, SymBV):
        raise TypeError(f"Expected SymBV, got {type(expr).__name__}")
    if expr.op == ExprOp.BV_CONST:
        return bv_const(-int(expr.payload), expr.width)
    if expr.op == ExprOp.BV_NEG:
        assert isinstance(expr.children[0], SymBV)
        return expr.children[0]
    return _intern(ExprOp.BV_NEG, expr.sort, (expr,))


def bv_not(expr: SymBV) -> SymBV:
    if not isinstance(expr, SymBV):
        raise TypeError(f"Expected SymBV, got {type(expr).__name__}")
    if expr.op == ExprOp.BV_CONST:
        return bv_const(~int(expr.payload), expr.width)
    if expr.op == ExprOp.BV_NOT:
        assert isinstance(expr.children[0], SymBV)
        return expr.children[0]
    return _intern(ExprOp.BV_NOT, expr.sort, (expr,))


def bv_add(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) + int(b.payload), w)
    if a.op == ExprOp.BV_CONST and a.payload == 0:
        return b
    if b.op == ExprOp.BV_CONST and b.payload == 0:
        return a
    if (a.op == ExprOp.BV_NEG and a.children[0] is b) or (
        b.op == ExprOp.BV_NEG and b.children[0] is a
    ):
        return bv_const(0, w)
    # Associate constants: (x + c1) + c2 -> x + (c1 + c2)
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.BV_CONST and a.op == ExprOp.BV_ADD and a.children[1].op == ExprOp.BV_CONST:
        c_sum = mask_bv(int(a.children[1].payload) + int(b.payload), w)
        return bv_add(a.children[0], bv_const(c_sum, w))  # type: ignore[arg-type]
    if b.op == ExprOp.BV_CONST and a.op == ExprOp.BV_SUB and a.children[1].op == ExprOp.BV_CONST:
        c_net = mask_bv(int(b.payload) - int(a.children[1].payload), w)
        return bv_add(a.children[0], bv_const(c_net, w))  # type: ignore[arg-type]
    return _intern(ExprOp.BV_ADD, sort, (a, b))


def bv_sub(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) - int(b.payload), w)
    if b.op == ExprOp.BV_CONST and b.payload == 0:
        return a
    if a.op == ExprOp.BV_CONST and a.payload == 0:
        return bv_neg(b)
    if a is b:
        return bv_const(0, w)
    if b.op == ExprOp.BV_CONST:
        # Canonicalize (x + c1) - c2 and (x - c1) - c2
        if a.op == ExprOp.BV_ADD and a.children[1].op == ExprOp.BV_CONST:
            return bv_add(a.children[0], bv_const(int(a.children[1].payload) - int(b.payload), w))  # type: ignore[arg-type]
        if a.op == ExprOp.BV_SUB and a.children[1].op == ExprOp.BV_CONST:
            return bv_sub(a.children[0], bv_const(int(a.children[1].payload) + int(b.payload), w))  # type: ignore[arg-type]
    # (x + y) - y -> x, (y + x) - y -> x
    if a.op == ExprOp.BV_ADD:
        if a.children[1] is b:
            return a.children[0]  # type: ignore[return-value]
        if a.children[0] is b:
            return a.children[1]  # type: ignore[return-value]
    return _intern(ExprOp.BV_SUB, sort, (a, b))


def bv_mul(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) * int(b.payload), w)
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.BV_CONST:
        val = int(b.payload)
        if val == 0:
            return bv_const(0, w)
        if val == 1:
            return a
        if val == sort.mask:
            return bv_neg(a)
        if a.op == ExprOp.BV_MUL and a.children[1].op == ExprOp.BV_CONST:
            return bv_mul(a.children[0], bv_const(int(a.children[1].payload) * val, w))  # type: ignore[arg-type]
    return _intern(ExprOp.BV_MUL, sort, (a, b))


def bv_udiv(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(bv_udiv_val(int(a.payload), int(b.payload), w), w)
    if b.op == ExprOp.BV_CONST and int(b.payload) == 1:
        return a
    return _intern(ExprOp.BV_UDIV, bv_sort(w), (a, b))


def bv_urem(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(bv_urem_val(int(a.payload), int(b.payload), w), w)
    if b.op == ExprOp.BV_CONST and int(b.payload) == 1:
        return bv_const(0, w)
    return _intern(ExprOp.BV_UREM, bv_sort(w), (a, b))


def bv_sdiv(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(bv_sdiv_val(int(a.payload), int(b.payload), w), w)
    if b.op == ExprOp.BV_CONST and int(b.payload) == 1:
        return a
    return _intern(ExprOp.BV_SDIV, bv_sort(w), (a, b))


def bv_srem(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(bv_srem_val(int(a.payload), int(b.payload), w), w)
    if b.op == ExprOp.BV_CONST and int(b.payload) == 1:
        return bv_const(0, w)
    return _intern(ExprOp.BV_SREM, bv_sort(w), (a, b))


def bv_and(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) & int(b.payload), w)
    if a is b:
        return a
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.BV_CONST:
        if int(b.payload) == 0:
            return bv_const(0, w)
        if int(b.payload) == sort.mask:
            return a
    if (a.op == ExprOp.BV_NOT and a.children[0] is b) or (
        b.op == ExprOp.BV_NOT and b.children[0] is a
    ):
        return bv_const(0, w)
    return _intern(ExprOp.BV_AND, sort, (a, b))


def bv_or(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) | int(b.payload), w)
    if a is b:
        return a
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.BV_CONST:
        if int(b.payload) == 0:
            return a
        if int(b.payload) == sort.mask:
            return bv_const(sort.mask, w)
    if (a.op == ExprOp.BV_NOT and a.children[0] is b) or (
        b.op == ExprOp.BV_NOT and b.children[0] is a
    ):
        return bv_const(sort.mask, w)
    return _intern(ExprOp.BV_OR, sort, (a, b))


def bv_xor(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bv_const(int(a.payload) ^ int(b.payload), w)
    if a is b:
        return bv_const(0, w)
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.BV_CONST:
        if int(b.payload) == 0:
            return a
        if int(b.payload) == sort.mask:
            return bv_not(a)
    return _intern(ExprOp.BV_XOR, sort, (a, b))


def _bv_shift(op: ExprOp, lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    sort = bv_sort(w)
    if b.op == ExprOp.BV_CONST:
        sh = int(b.payload)
        if sh == 0:
            return a
        if sh >= w:
            if op == ExprOp.BV_ASHR:
                if a.op == ExprOp.BV_CONST:
                    return bv_const(sort.mask if to_signed(int(a.payload), w) < 0 else 0, w)
                # Keep symbolic ASHR >= w only if a isn't const, or evaluate sign fill
            else:
                return bv_const(0, w)
        if a.op == ExprOp.BV_CONST:
            va = int(a.payload)
            if op == ExprOp.BV_SHL:
                return bv_const((va << sh) & sort.mask, w)
            if op == ExprOp.BV_LSHR:
                return bv_const(va >> sh, w)
            # BV_ASHR
            sa = to_signed(va, w)
            return bv_const((sa >> min(sh, w)) & sort.mask, w)
    return _intern(op, sort, (a, b))


def bv_shl(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    return _bv_shift(ExprOp.BV_SHL, lhs, rhs)


def bv_lshr(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    return _bv_shift(ExprOp.BV_LSHR, lhs, rhs)


def bv_ashr(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBV:
    return _bv_shift(ExprOp.BV_ASHR, lhs, rhs)


def bv_concat(hi: SymBV, lo: SymBV) -> SymBV:
    if not isinstance(hi, SymBV) or not isinstance(lo, SymBV):
        raise TypeError("bv_concat requires two SymBV operands")
    total_w = hi.width + lo.width
    if hi.op == ExprOp.BV_CONST and lo.op == ExprOp.BV_CONST:
        val = (int(hi.payload) << lo.width) | int(lo.payload)
        return bv_const(val, total_w)
    # Recombine adjacent slices from same base: concat(extract(x, h, m+1), extract(x, m, l))
    if (
        hi.op == ExprOp.BV_EXTRACT
        and lo.op == ExprOp.BV_EXTRACT
        and hi.children[0] is lo.children[0]
        and hi.payload[1] == lo.payload[0] + 1
    ):
        return bv_extract(hi.children[0], hi.payload[0], lo.payload[1])  # type: ignore[arg-type]
    return _intern(ExprOp.BV_CONCAT, bv_sort(total_w), (hi, lo))


def bv_extract(expr: SymBV, hi: int, lo: int) -> SymBV:
    if not isinstance(expr, SymBV):
        raise TypeError(f"Expected SymBV, got {type(expr).__name__}")
    if lo < 0 or hi < lo or hi >= expr.width:
        raise ValueError(f"Invalid extract range [{hi}:{lo}] for width {expr.width}")
    out_w = hi - lo + 1
    if lo == 0 and hi == expr.width - 1:
        return expr
    if expr.op == ExprOp.BV_CONST:
        return bv_const((int(expr.payload) >> lo) & ((1 << out_w) - 1), out_w)
    if expr.op == ExprOp.BV_EXTRACT:
        sub_lo = expr.payload[1]
        return bv_extract(expr.children[0], sub_lo + hi, sub_lo + lo)  # type: ignore[arg-type]
    if expr.op == ExprOp.BV_CONCAT:
        hi_part, lo_part = expr.children[0], expr.children[1]
        lo_w = lo_part.width
        if hi < lo_w:
            return bv_extract(lo_part, hi, lo)  # type: ignore[arg-type]
        if lo >= lo_w:
            return bv_extract(hi_part, hi - lo_w, lo - lo_w)  # type: ignore[arg-type]
    return _intern(ExprOp.BV_EXTRACT, bv_sort(out_w), (expr,), (hi, lo))


def bv_zext(expr: SymBV, target_width: int) -> SymBV:
    """Zero-extend `expr` to `target_width` bits (must satisfy target_width >= expr.width)."""
    if not isinstance(expr, SymBV):
        raise TypeError(f"Expected SymBV, got {type(expr).__name__}")
    if target_width < expr.width:
        raise ValueError(f"Cannot zext {expr.width}-bit BV to narrower {target_width}-bit")
    if target_width == expr.width:
        return expr
    if expr.op == ExprOp.BV_CONST:
        return bv_const(int(expr.payload), target_width)
    return _intern(ExprOp.BV_ZEXT, bv_sort(target_width), (expr,), target_width - expr.width)


def bv_sext(expr: SymBV, target_width: int) -> SymBV:
    """Sign-extend `expr` to `target_width` bits (must satisfy target_width >= expr.width)."""
    if not isinstance(expr, SymBV):
        raise TypeError(f"Expected SymBV, got {type(expr).__name__}")
    if target_width < expr.width:
        raise ValueError(f"Cannot sext {expr.width}-bit BV to narrower {target_width}-bit")
    if target_width == expr.width:
        return expr
    if expr.op == ExprOp.BV_CONST:
        return bv_const(to_signed(int(expr.payload), expr.width), target_width)
    return _intern(ExprOp.BV_SEXT, bv_sort(target_width), (expr,), target_width - expr.width)


def bv_resize(expr: SymBV, target_width: int, signed: bool = False) -> SymBV:
    """Resize a SymBV to `target_width` via truncation or sign/zero extension."""
    if expr.width == target_width:
        return expr
    if expr.width > target_width:
        return bv_extract(expr, target_width - 1, 0)
    return bv_sext(expr, target_width) if signed else bv_zext(expr, target_width)


# ---------------------------------------------------------------------------
# Bitvector Comparisons
# ---------------------------------------------------------------------------


def bv_ult(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a is b:
        return _FALSE
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bool_const(int(a.payload) < int(b.payload))
    if b.op == ExprOp.BV_CONST and int(b.payload) == 0:
        return _FALSE
    if a.op == ExprOp.BV_CONST and int(a.payload) == (1 << w) - 1:
        return _FALSE
    return _intern(ExprOp.BV_ULT, BOOL_SORT, (a, b))


def bv_ule(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a is b:
        return _TRUE
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bool_const(int(a.payload) <= int(b.payload))
    if a.op == ExprOp.BV_CONST and int(a.payload) == 0:
        return _TRUE
    if b.op == ExprOp.BV_CONST and int(b.payload) == (1 << w) - 1:
        return _TRUE
    return _intern(ExprOp.BV_ULE, BOOL_SORT, (a, b))


def bv_ugt(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    return bv_ult(rhs, lhs)


def bv_uge(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    return bv_ule(rhs, lhs)


def bv_slt(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a is b:
        return _FALSE
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bool_const(to_signed(int(a.payload), w) < to_signed(int(b.payload), w))
    min_s = -(1 << (w - 1))
    max_s = (1 << (w - 1)) - 1
    if b.op == ExprOp.BV_CONST and to_signed(int(b.payload), w) == min_s:
        return _FALSE
    if a.op == ExprOp.BV_CONST and to_signed(int(a.payload), w) == max_s:
        return _FALSE
    return _intern(ExprOp.BV_SLT, BOOL_SORT, (a, b))


def bv_sle(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    a, b, w = _coerce_bv_pair(lhs, rhs)
    if a is b:
        return _TRUE
    if a.op == ExprOp.BV_CONST and b.op == ExprOp.BV_CONST:
        return bool_const(to_signed(int(a.payload), w) <= to_signed(int(b.payload), w))
    min_s = -(1 << (w - 1))
    max_s = (1 << (w - 1)) - 1
    if a.op == ExprOp.BV_CONST and to_signed(int(a.payload), w) == min_s:
        return _TRUE
    if b.op == ExprOp.BV_CONST and to_signed(int(b.payload), w) == max_s:
        return _TRUE
    return _intern(ExprOp.BV_SLE, BOOL_SORT, (a, b))


def bv_sgt(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    return bv_slt(rhs, lhs)


def bv_sge(lhs: Union[SymBV, int], rhs: Union[SymBV, int]) -> SymBool:
    return bv_sle(rhs, lhs)


# ---------------------------------------------------------------------------
# Linear Integer Arithmetic Constructors
# ---------------------------------------------------------------------------


def int_neg(expr: Union[SymInt, int]) -> SymInt:
    a = _coerce_int(expr)
    if a.op == ExprOp.INT_CONST:
        return int_const(-int(a.payload))
    if a.op == ExprOp.INT_NEG:
        assert isinstance(a.children[0], SymInt)
        return a.children[0]
    return _intern(ExprOp.INT_NEG, INT_SORT, (a,))


def int_add(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymInt:
    a, b = _coerce_int_pair(lhs, rhs)
    if a.op == ExprOp.INT_CONST and b.op == ExprOp.INT_CONST:
        return int_const(int(a.payload) + int(b.payload))
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.INT_CONST and int(b.payload) == 0:
        return a
    return _intern(ExprOp.INT_ADD, INT_SORT, (a, b))


def int_sub(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymInt:
    a, b = _coerce_int_pair(lhs, rhs)
    if a.op == ExprOp.INT_CONST and b.op == ExprOp.INT_CONST:
        return int_const(int(a.payload) - int(b.payload))
    if b.op == ExprOp.INT_CONST and int(b.payload) == 0:
        return a
    if a is b:
        return int_const(0)
    return _intern(ExprOp.INT_SUB, INT_SORT, (a, b))


def int_mul(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymInt:
    a, b = _coerce_int_pair(lhs, rhs)
    if a.op == ExprOp.INT_CONST and b.op == ExprOp.INT_CONST:
        return int_const(int(a.payload) * int(b.payload))
    a, b = _order_pair(a, b)  # type: ignore[assignment]
    if b.op == ExprOp.INT_CONST:
        v = int(b.payload)
        if v == 0:
            return int_const(0)
        if v == 1:
            return a
        if v == -1:
            return int_neg(a)
    return _intern(ExprOp.INT_MUL, INT_SORT, (a, b))


def int_lt(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymBool:
    a, b = _coerce_int_pair(lhs, rhs)
    if a is b:
        return _FALSE
    if a.op == ExprOp.INT_CONST and b.op == ExprOp.INT_CONST:
        return bool_const(int(a.payload) < int(b.payload))
    return _intern(ExprOp.INT_LT, BOOL_SORT, (a, b))


def int_le(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymBool:
    a, b = _coerce_int_pair(lhs, rhs)
    if a is b:
        return _TRUE
    if a.op == ExprOp.INT_CONST and b.op == ExprOp.INT_CONST:
        return bool_const(int(a.payload) <= int(b.payload))
    return _intern(ExprOp.INT_LE, BOOL_SORT, (a, b))


def int_gt(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymBool:
    return int_lt(rhs, lhs)


def int_ge(lhs: Union[SymInt, int], rhs: Union[SymInt, int]) -> SymBool:
    return int_le(rhs, lhs)


# ---------------------------------------------------------------------------
# Functional Array Constructors
# ---------------------------------------------------------------------------


def select(arr: SymArray, index: Union[SymExpr, int, bool]) -> SymExpr:
    if not isinstance(arr, SymArray):
        raise TypeError(f"Expected SymArray, got {type(arr).__name__}")
    idx = _coerce_to_sort(index, arr.index_sort)
    # McCarthy ROW simplifications when statically decidable
    cur: SymExpr = arr
    while cur.op == ExprOp.STORE:
        base_arr, wr_idx, wr_val = cur.children
        if wr_idx is idx:
            return wr_val
        if wr_idx.is_const and idx.is_const and wr_idx.payload != idx.payload:
            cur = base_arr
            continue
        break
    if cur.op == ExprOp.CONST_ARRAY:
        return cur.children[0]
    return _intern(ExprOp.SELECT, arr.elem_sort, (cur, idx))


def store(
    arr: SymArray,
    index: Union[SymExpr, int, bool],
    value: Union[SymExpr, int, bool],
) -> SymArray:
    if not isinstance(arr, SymArray):
        raise TypeError(f"Expected SymArray, got {type(arr).__name__}")
    idx = _coerce_to_sort(index, arr.index_sort)
    val = _coerce_to_sort(value, arr.elem_sort)
    # Redundant store: store(arr, i, select(arr, i)) -> arr
    if val.op == ExprOp.SELECT and val.children[0] is arr and val.children[1] is idx:
        return arr
    # Overwrite same index: store(store(arr, i, v1), i, v2) -> store(arr, i, v2)
    if arr.op == ExprOp.STORE and arr.children[1] is idx:
        return store(arr.children[0], idx, val)  # type: ignore[arg-type]
    # Storing default into const_array
    if arr.op == ExprOp.CONST_ARRAY and arr.children[0] is val:
        return arr
    return _intern(ExprOp.STORE, arr.sort, (arr, idx, val))


# ---------------------------------------------------------------------------
# Iterative DAG Traversal, Free Variables, Substitution, Formatting
# ---------------------------------------------------------------------------


def _postorder(roots: Iterable[SymExpr]) -> List[SymExpr]:
    """Iterative topological postorder traversal over DAG nodes."""
    visited: Set[int] = set()
    order: List[SymExpr] = []
    stack: List[Tuple[SymExpr, bool]] = [(r, False) for r in roots]
    while stack:
        node, expanded = stack.pop()
        nid = node.node_id
        if nid in visited:
            continue
        if expanded:
            visited.add(nid)
            order.append(node)
        else:
            stack.append((node, True))
            for ch in reversed(node.children):
                if ch.node_id not in visited:
                    stack.append((ch, False))
    return order


def free_vars(expr: SymExpr) -> Set[SymExpr]:
    """Return all variable leaf expressions occurring in `expr`."""
    return {node for node in _postorder((expr,)) if node.is_var}


def expr_size(expr: SymExpr) -> int:
    """Return the number of unique DAG nodes reachable from `expr`."""
    return len(_postorder((expr,)))


def _rebuild_op(node: SymExpr, new_children: Tuple[SymExpr, ...]) -> SymExpr:
    op = node.op
    if op == ExprOp.LNOT:
        return lnot(new_children[0])  # type: ignore[arg-type]
    if op == ExprOp.LAND:
        return land(*new_children)  # type: ignore[arg-type]
    if op == ExprOp.LOR:
        return lor(*new_children)  # type: ignore[arg-type]
    if op == ExprOp.IMPLIES:
        return implies(new_children[0], new_children[1])  # type: ignore[arg-type]
    if op == ExprOp.LXOR:
        return lxor(new_children[0], new_children[1])  # type: ignore[arg-type]
    if op == ExprOp.IFF:
        return iff(new_children[0], new_children[1])  # type: ignore[arg-type]
    if op == ExprOp.EQ:
        return eq(new_children[0], new_children[1])
    if op == ExprOp.NEQ:
        return neq(new_children[0], new_children[1])
    if op == ExprOp.ITE:
        return ite(new_children[0], new_children[1], new_children[2])  # type: ignore[arg-type]

    bv_unary = {
        ExprOp.BV_NEG: bv_neg,
        ExprOp.BV_NOT: bv_not,
    }
    if op in bv_unary:
        return bv_unary[op](new_children[0])  # type: ignore[arg-type]

    bv_binary = {
        ExprOp.BV_ADD: bv_add,
        ExprOp.BV_SUB: bv_sub,
        ExprOp.BV_MUL: bv_mul,
        ExprOp.BV_SDIV: bv_sdiv,
        ExprOp.BV_UDIV: bv_udiv,
        ExprOp.BV_SREM: bv_srem,
        ExprOp.BV_UREM: bv_urem,
        ExprOp.BV_AND: bv_and,
        ExprOp.BV_OR: bv_or,
        ExprOp.BV_XOR: bv_xor,
        ExprOp.BV_SHL: bv_shl,
        ExprOp.BV_LSHR: bv_lshr,
        ExprOp.BV_ASHR: bv_ashr,
        ExprOp.BV_CONCAT: bv_concat,
        ExprOp.BV_ULT: bv_ult,
        ExprOp.BV_ULE: bv_ule,
        ExprOp.BV_SLT: bv_slt,
        ExprOp.BV_SLE: bv_sle,
    }
    if op in bv_binary:
        return bv_binary[op](new_children[0], new_children[1])  # type: ignore[arg-type]

    if op == ExprOp.BV_EXTRACT:
        hi, lo = node.payload
        return bv_extract(new_children[0], hi, lo)  # type: ignore[arg-type]
    if op == ExprOp.BV_ZEXT:
        return bv_zext(new_children[0], node.sort.width)  # type: ignore[arg-type]
    if op == ExprOp.BV_SEXT:
        return bv_sext(new_children[0], node.sort.width)  # type: ignore[arg-type]

    int_ops = {
        ExprOp.INT_ADD: int_add,
        ExprOp.INT_SUB: int_sub,
        ExprOp.INT_MUL: int_mul,
        ExprOp.INT_LT: int_lt,
        ExprOp.INT_LE: int_le,
    }
    if op in int_ops:
        return int_ops[op](new_children[0], new_children[1])  # type: ignore[arg-type]
    if op == ExprOp.INT_NEG:
        return int_neg(new_children[0])  # type: ignore[arg-type]

    if op == ExprOp.SELECT:
        return select(new_children[0], new_children[1])  # type: ignore[arg-type]
    if op == ExprOp.STORE:
        return store(new_children[0], new_children[1], new_children[2])  # type: ignore[arg-type]
    if op == ExprOp.CONST_ARRAY:
        assert isinstance(node.sort, ArraySort)
        return const_array(node.sort.index_sort, new_children[0])
    if op == ExprOp.UF_APP:
        return uf_app(node.payload, new_children, node.sort)
    return node


def substitute(expr: SymExpr, mapping: Mapping[SymExpr, SymExpr]) -> SymExpr:
    """Simultaneously substitute subexpressions in `mapping` across `expr` (DAG-memoized)."""
    if not mapping:
        return expr
    memo: Dict[int, SymExpr] = {k.node_id: v for k, v in mapping.items()}
    for node in _postorder((expr,)):
        nid = node.node_id
        if nid in memo:
            continue
        if not node.children:
            memo[nid] = node
            continue
        changed = False
        new_ch: List[SymExpr] = []
        for ch in node.children:
            rep = memo[ch.node_id]
            if rep is not ch:
                changed = True
            new_ch.append(rep)
        memo[nid] = _rebuild_op(node, tuple(new_ch)) if changed else node
    return memo[expr.node_id]


def rewrite(expr: SymExpr, transform: Callable[[SymExpr], Optional[SymExpr]]) -> SymExpr:
    """Bottom-up memoized DAG rewrite applying `transform` to each node."""
    memo: Dict[int, SymExpr] = {}
    for node in _postorder((expr,)):
        new_ch = tuple(memo[c.node_id] for c in node.children)
        rebuilt = _rebuild_op(node, new_ch) if new_ch != node.children else node
        replaced = transform(rebuilt)
        memo[node.node_id] = replaced if replaced is not None else rebuilt
    return memo[expr.node_id]


def format_expr(expr: SymExpr, max_depth: int = 16) -> str:
    """Format a symbolic expression in readable SMT-LIB-like prefix notation."""
    memo: Dict[Tuple[int, int], str] = {}

    def fmt(node: SymExpr, depth: int) -> str:
        key = (node.node_id, min(depth, max_depth))
        if key in memo:
            return memo[key]
        op = node.op
        if op == ExprOp.BOOL_CONST:
            res = "true" if node.payload else "false"
        elif op == ExprOp.BV_CONST:
            res = f"0x{int(node.payload):x}:{node.width}"
        elif op == ExprOp.INT_CONST:
            res = str(node.payload)
        elif node.is_var:
            res = str(node.payload)
        elif depth >= max_depth:
            res = f"({op.value} ...#{node.node_id})"
        elif op == ExprOp.BV_EXTRACT:
            hi, lo = node.payload
            res = f"(extract[{hi}:{lo}] {fmt(node.children[0], depth + 1)})"
        elif op in (ExprOp.BV_ZEXT, ExprOp.BV_SEXT):
            res = f"({op.value}[{node.payload}] {fmt(node.children[0], depth + 1)})"
        elif op == ExprOp.UF_APP:
            args_s = " ".join(fmt(c, depth + 1) for c in node.children)
            res = f"({node.payload} {args_s})" if args_s else f"({node.payload})"
        else:
            args_s = " ".join(fmt(c, depth + 1) for c in node.children)
            res = f"({op.value} {args_s})"
        memo[key] = res
        return res

    return fmt(expr, 0)


__all__ = [
    "ArraySort",
    "BOOL_SORT",
    "BVSort",
    "BoolSort",
    "ExprOp",
    "FALSE",
    "INT_SORT",
    "IntSort",
    "Sort",
    "SortKind",
    "SymArray",
    "SymBV",
    "SymBool",
    "SymExpr",
    "SymInt",
    "TRUE",
    "UninterpretedSort",
    "array_sort",
    "array_var",
    "bool_const",
    "bool_var",
    "bv_add",
    "bv_and",
    "bv_ashr",
    "bv_concat",
    "bv_const",
    "bv_extract",
    "bv_lshr",
    "bv_mul",
    "bv_neg",
    "bv_not",
    "bv_or",
    "bv_resize",
    "bv_sdiv",
    "bv_sdiv_val",
    "bv_sext",
    "bv_sge",
    "bv_sgt",
    "bv_shl",
    "bv_sle",
    "bv_slt",
    "bv_sort",
    "bv_srem",
    "bv_srem_val",
    "bv_sub",
    "bv_udiv",
    "bv_udiv_val",
    "bv_uge",
    "bv_ugt",
    "bv_ule",
    "bv_ult",
    "bv_urem",
    "bv_urem_val",
    "bv_var",
    "bv_xor",
    "bv_zext",
    "const_array",
    "eq",
    "expr_size",
    "format_expr",
    "free_vars",
    "iff",
    "implies",
    "int_add",
    "int_const",
    "int_ge",
    "int_gt",
    "int_le",
    "int_lt",
    "int_mul",
    "int_neg",
    "int_sub",
    "int_var",
    "ite",
    "land",
    "lnot",
    "lor",
    "lxor",
    "mask_bv",
    "neq",
    "rewrite",
    "select",
    "store",
    "substitute",
    "to_signed",
    "uf_app",
]
