"""Static C/Systems Type System, data layout, and synchronization/memory type descriptors."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class TypeKind(str, Enum):
    VOID = "void"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    POINTER = "pointer"
    ARRAY = "array"
    STRUCT = "struct"
    UNION = "union"
    ENUM = "enum"
    FUNCTION = "function"
    LOCK = "lock"
    ATOMIC = "atomic"
    THREAD = "thread"
    CONDVAR = "condvar"
    BARRIER = "barrier"
    SEMAPHORE = "semaphore"


class LockKind(str, Enum):
    MUTEX = "mutex"
    RECURSIVE_MUTEX = "recursive_mutex"
    RWLOCK = "rwlock"
    SPINLOCK = "spinlock"


@dataclass(frozen=True)
class Qualifiers:
    is_const: bool = False
    is_volatile: bool = False
    is_restrict: bool = False

    def merge(self, other: Qualifiers) -> Qualifiers:
        return Qualifiers(
            is_const=self.is_const or other.is_const,
            is_volatile=self.is_volatile or other.is_volatile,
            is_restrict=self.is_restrict or other.is_restrict,
        )

    def format_prefix(self) -> str:
        parts: List[str] = []
        if self.is_const:
            parts.append("const")
        if self.is_volatile:
            parts.append("volatile")
        if self.is_restrict:
            parts.append("restrict")
        return " ".join(parts)


@dataclass(frozen=True)
class DataLayout:
    """Target architecture ABI layout (defaults to 64-bit LP64)."""

    pointer_size: int = 8
    pointer_align: int = 8
    short_size: int = 2
    int_size: int = 4
    long_size: int = 8
    long_long_size: int = 8
    float_size: int = 4
    double_size: int = 8
    lock_object_size: int = 40
    condvar_object_size: int = 48
    rwlock_object_size: int = 56
    semaphore_object_size: int = 32
    barrier_object_size: int = 32
    thread_handle_size: int = 8

    @staticmethod
    def align_up(offset: int, align: int) -> int:
        if align <= 1:
            return offset
        rem = offset % align
        return offset if rem == 0 else offset + (align - rem)


class Type:
    """Base class for all canonical and composite types."""

    kind: TypeKind
    qualifiers: Qualifiers = Qualifiers()

    def size_bytes(self, layout: DataLayout) -> int:
        raise NotImplementedError

    def align_bytes(self, layout: DataLayout) -> int:
        raise NotImplementedError

    def is_integer(self) -> bool:
        return False

    def is_signed(self) -> bool:
        return False

    def is_arithmetic(self) -> bool:
        return False

    def is_scalar(self) -> bool:
        return False

    def is_pointer(self) -> bool:
        return False

    def is_aggregate(self) -> bool:
        return False

    def is_sync_object(self) -> bool:
        return False

    def strip_qualifiers(self) -> Type:
        return self

    def format_c(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.format_c()


@dataclass(frozen=True)
class VoidType(Type):
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.VOID, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return 0

    def align_bytes(self, layout: DataLayout) -> int:
        return 1

    def format_c(self) -> str:
        q = self.qualifiers.format_prefix()
        return f"{q} void".strip()


@dataclass(frozen=True)
class BoolType(Type):
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.BOOL, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return 1

    def align_bytes(self, layout: DataLayout) -> int:
        return 1

    def is_integer(self) -> bool:
        return True

    def is_arithmetic(self) -> bool:
        return True

    def is_scalar(self) -> bool:
        return True

    def format_c(self) -> str:
        q = self.qualifiers.format_prefix()
        return f"{q} bool".strip()


@dataclass(frozen=True)
class IntType(Type):
    bit_width: int
    signed: bool = True
    name_hint: str = ""
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.INT, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return max(1, (self.bit_width + 7) // 8)

    def align_bytes(self, layout: DataLayout) -> int:
        return min(layout.pointer_align, self.size_bytes(layout))

    def is_integer(self) -> bool:
        return True

    def is_signed(self) -> bool:
        return self.signed

    def is_arithmetic(self) -> bool:
        return True

    def is_scalar(self) -> bool:
        return True

    @property
    def min_value(self) -> int:
        if not self.signed:
            return 0
        return -(1 << (self.bit_width - 1))

    @property
    def max_value(self) -> int:
        if not self.signed:
            return (1 << self.bit_width) - 1
        return (1 << (self.bit_width - 1)) - 1

    def format_c(self) -> str:
        base = self.name_hint or (
            f"int{self.bit_width}_t" if self.signed else f"uint{self.bit_width}_t"
        )
        q = self.qualifiers.format_prefix()
        return f"{q} {base}".strip()


@dataclass(frozen=True)
class FloatType(Type):
    bit_width: int = 64
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.FLOAT, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return layout.float_size if self.bit_width == 32 else layout.double_size

    def align_bytes(self, layout: DataLayout) -> int:
        return self.size_bytes(layout)

    def is_arithmetic(self) -> bool:
        return True

    def is_scalar(self) -> bool:
        return True

    def format_c(self) -> str:
        base = "float" if self.bit_width == 32 else "double"
        q = self.qualifiers.format_prefix()
        return f"{q} {base}".strip()


@dataclass(frozen=True)
class PointerType(Type):
    pointee: Type
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.POINTER, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_size

    def align_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_align

    def is_scalar(self) -> bool:
        return True

    def is_pointer(self) -> bool:
        return True

    def format_c(self) -> str:
        q = self.qualifiers.format_prefix()
        base = f"{self.pointee.format_c()}*"
        return f"{base} {q}".strip()


@dataclass(frozen=True)
class ArrayType(Type):
    element: Type
    length: Optional[int] = None  # None represents unsized / flexible array
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.ARRAY, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        if self.length is None:
            return 0
        return self.element.size_bytes(layout) * self.length

    def align_bytes(self, layout: DataLayout) -> int:
        return self.element.align_bytes(layout)

    def is_aggregate(self) -> bool:
        return True

    def format_c(self) -> str:
        dim = "" if self.length is None else str(self.length)
        return f"{self.element.format_c()}[{dim}]"


@dataclass(frozen=True)
class StructField:
    name: str
    field_type: Type
    offset_bytes: int = 0
    bitfield_width: Optional[int] = None


@dataclass
class StructType(Type):
    name: str
    fields: List[StructField] = field(default_factory=list)
    is_complete: bool = False
    packed: bool = False
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = TypeKind.STRUCT
    _cached_size: Optional[int] = field(default=None, repr=False, compare=False)
    _cached_align: Optional[int] = field(default=None, repr=False, compare=False)

    def compute_layout(self, layout: DataLayout) -> None:
        if not self.is_complete:
            self._cached_size = 0
            self._cached_align = 1
            return
        offset = 0
        max_align = 1
        laid_out: List[StructField] = []
        for fld in self.fields:
            f_align = 1 if self.packed else max(1, fld.field_type.align_bytes(layout))
            f_size = fld.field_type.size_bytes(layout)
            offset = DataLayout.align_up(offset, f_align)
            laid_out.append(
                StructField(
                    name=fld.name,
                    field_type=fld.field_type,
                    offset_bytes=offset,
                    bitfield_width=fld.bitfield_width,
                )
            )
            offset += f_size
            if f_align > max_align:
                max_align = f_align
        self.fields = laid_out
        self._cached_align = max_align
        self._cached_size = DataLayout.align_up(offset, max_align)

    def get_field(self, name: str) -> Optional[StructField]:
        for fld in self.fields:
            if fld.name == name:
                return fld
        return None

    def field_index(self, name: str) -> Optional[int]:
        for idx, fld in enumerate(self.fields):
            if fld.name == name:
                return idx
        return None

    def size_bytes(self, layout: DataLayout) -> int:
        if self._cached_size is None:
            self.compute_layout(layout)
        return self._cached_size or 0

    def align_bytes(self, layout: DataLayout) -> int:
        if self._cached_align is None:
            self.compute_layout(layout)
        return self._cached_align or 1

    def is_aggregate(self) -> bool:
        return True

    def format_c(self) -> str:
        return f"struct {self.name}"

    def __hash__(self) -> int:
        return hash((self.kind, self.name))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructType):
            return False
        return self.name == other.name


@dataclass
class UnionType(Type):
    name: str
    fields: List[StructField] = field(default_factory=list)
    is_complete: bool = False
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = TypeKind.UNION
    _cached_size: Optional[int] = field(default=None, repr=False, compare=False)
    _cached_align: Optional[int] = field(default=None, repr=False, compare=False)

    def compute_layout(self, layout: DataLayout) -> None:
        if not self.is_complete:
            self._cached_size = 0
            self._cached_align = 1
            return
        max_size = 0
        max_align = 1
        laid_out: List[StructField] = []
        for fld in self.fields:
            f_align = max(1, fld.field_type.align_bytes(layout))
            f_size = fld.field_type.size_bytes(layout)
            laid_out.append(StructField(name=fld.name, field_type=fld.field_type, offset_bytes=0))
            max_size = max(max_size, f_size)
            max_align = max(max_align, f_align)
        self.fields = laid_out
        self._cached_align = max_align
        self._cached_size = DataLayout.align_up(max_size, max_align)

    def get_field(self, name: str) -> Optional[StructField]:
        for fld in self.fields:
            if fld.name == name:
                return fld
        return None

    def size_bytes(self, layout: DataLayout) -> int:
        if self._cached_size is None:
            self.compute_layout(layout)
        return self._cached_size or 0

    def align_bytes(self, layout: DataLayout) -> int:
        if self._cached_align is None:
            self.compute_layout(layout)
        return self._cached_align or 1

    def is_aggregate(self) -> bool:
        return True

    def format_c(self) -> str:
        return f"union {self.name}"

    def __hash__(self) -> int:
        return hash((self.kind, self.name))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnionType):
            return False
        return self.name == other.name


@dataclass
class EnumType(Type):
    name: str
    enumerators: Dict[str, int] = field(default_factory=dict)
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = TypeKind.ENUM

    def size_bytes(self, layout: DataLayout) -> int:
        return layout.int_size

    def align_bytes(self, layout: DataLayout) -> int:
        return layout.int_size

    def is_integer(self) -> bool:
        return True

    def is_signed(self) -> bool:
        return True

    def is_arithmetic(self) -> bool:
        return True

    def is_scalar(self) -> bool:
        return True

    def format_c(self) -> str:
        return f"enum {self.name}"

    def __hash__(self) -> int:
        return hash((self.kind, self.name))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EnumType) and self.name == other.name


@dataclass(frozen=True)
class FunctionType(Type):
    return_type: Type
    param_types: Tuple[Type, ...]
    is_variadic: bool = False
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.FUNCTION, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_size

    def align_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_align

    def format_c(self) -> str:
        params = ", ".join(p.format_c() for p in self.param_types)
        if self.is_variadic:
            params = f"{params}, ..." if params else "..."
        return f"{self.return_type.format_c()}({params})"


@dataclass(frozen=True)
class LockType(Type):
    lock_kind: LockKind = LockKind.MUTEX
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.LOCK, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        if self.lock_kind == LockKind.RWLOCK:
            return layout.rwlock_object_size
        return layout.lock_object_size

    def align_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_align

    def is_sync_object(self) -> bool:
        return True

    def format_c(self) -> str:
        return {
            LockKind.MUTEX: "pthread_mutex_t",
            LockKind.RECURSIVE_MUTEX: "pthread_rmutex_t",
            LockKind.RWLOCK: "pthread_rwlock_t",
            LockKind.SPINLOCK: "pthread_spinlock_t",
        }[self.lock_kind]


@dataclass(frozen=True)
class AtomicType(Type):
    value_type: Type
    qualifiers: Qualifiers = Qualifiers()
    kind: TypeKind = field(default=TypeKind.ATOMIC, init=False)

    def size_bytes(self, layout: DataLayout) -> int:
        return self.value_type.size_bytes(layout)

    def align_bytes(self, layout: DataLayout) -> int:
        return self.value_type.align_bytes(layout)

    def is_sync_object(self) -> bool:
        return True

    def format_c(self) -> str:
        return f"_Atomic({self.value_type.format_c()})"


@dataclass(frozen=True)
class SyncPrimitiveType(Type):
    kind: TypeKind
    c_name: str
    qualifiers: Qualifiers = Qualifiers()

    def size_bytes(self, layout: DataLayout) -> int:
        if self.kind == TypeKind.THREAD:
            return layout.thread_handle_size
        if self.kind == TypeKind.CONDVAR:
            return layout.condvar_object_size
        if self.kind == TypeKind.SEMAPHORE:
            return layout.semaphore_object_size
        if self.kind == TypeKind.BARRIER:
            return layout.barrier_object_size
        return layout.pointer_size

    def align_bytes(self, layout: DataLayout) -> int:
        return layout.pointer_align

    def is_sync_object(self) -> bool:
        return True

    def format_c(self) -> str:
        return self.c_name


class TypeRegistry:
    """Central type registry holding builtin types, typedefs, structs, unions, and enums."""

    def __init__(self, layout: Optional[DataLayout] = None) -> None:
        self.layout = layout or DataLayout()
        self.void_t = VoidType()
        self.bool_t = BoolType()
        self.i8_t = IntType(8, True, "int8_t")
        self.u8_t = IntType(8, False, "uint8_t")
        self.char_t = IntType(8, True, "char")
        self.uchar_t = IntType(8, False, "unsigned char")
        self.i16_t = IntType(16, True, "short")
        self.u16_t = IntType(16, False, "unsigned short")
        self.i32_t = IntType(32, True, "int")
        self.u32_t = IntType(32, False, "unsigned int")
        self.i64_t = IntType(64, True, "long")
        self.u64_t = IntType(64, False, "unsigned long")
        self.size_t = IntType(64, False, "size_t")
        self.ssize_t = IntType(64, True, "ssize_t")
        self.intptr_t = IntType(64, True, "intptr_t")
        self.uintptr_t = IntType(64, False, "uintptr_t")
        self.f32_t = FloatType(32)
        self.f64_t = FloatType(64)
        self.void_ptr_t = PointerType(self.void_t)
        self.char_ptr_t = PointerType(self.char_t)

        # Concurrency types
        self.mutex_t = LockType(LockKind.MUTEX)
        self.rmutex_t = LockType(LockKind.RECURSIVE_MUTEX)
        self.rwlock_t = LockType(LockKind.RWLOCK)
        self.spinlock_t = LockType(LockKind.SPINLOCK)
        self.thread_t = SyncPrimitiveType(TypeKind.THREAD, "pthread_t")
        self.cond_t = SyncPrimitiveType(TypeKind.CONDVAR, "pthread_cond_t")
        self.sem_t = SyncPrimitiveType(TypeKind.SEMAPHORE, "sem_t")
        self.barrier_t = SyncPrimitiveType(TypeKind.BARRIER, "pthread_barrier_t")

        self.typedefs: Dict[str, Type] = {}
        self.structs: Dict[str, StructType] = {}
        self.unions: Dict[str, UnionType] = {}
        self.enums: Dict[str, EnumType] = {}
        self._register_builtin_typedefs()

    def _register_builtin_typedefs(self) -> None:
        builtins: Dict[str, Type] = {
            "void": self.void_t,
            "bool": self.bool_t,
            "_Bool": self.bool_t,
            "char": self.char_t,
            "int8_t": self.i8_t,
            "uint8_t": self.u8_t,
            "int16_t": self.i16_t,
            "uint16_t": self.u16_t,
            "int32_t": self.i32_t,
            "uint32_t": self.u32_t,
            "int64_t": self.i64_t,
            "uint64_t": self.u64_t,
            "size_t": self.size_t,
            "ssize_t": self.ssize_t,
            "ptrdiff_t": self.i64_t,
            "intptr_t": self.intptr_t,
            "uintptr_t": self.uintptr_t,
            "pthread_t": self.thread_t,
            "pthread_mutex_t": self.mutex_t,
            "pthread_rmutex_t": self.rmutex_t,
            "pthread_rwlock_t": self.rwlock_t,
            "pthread_spinlock_t": self.spinlock_t,
            "pthread_cond_t": self.cond_t,
            "pthread_barrier_t": self.barrier_t,
            "pthread_attr_t": self.i64_t,
            "pthread_mutexattr_t": self.i32_t,
            "pthread_condattr_t": self.i32_t,
            "sem_t": self.sem_t,
            "atomic_int": AtomicType(self.i32_t),
            "atomic_uint": AtomicType(self.u32_t),
            "atomic_long": AtomicType(self.i64_t),
            "atomic_ulong": AtomicType(self.u64_t),
            "atomic_bool": AtomicType(self.bool_t),
            "atomic_size_t": AtomicType(self.size_t),
        }
        self.typedefs.update(builtins)

    def register_typedef(self, name: str, target: Type) -> None:
        self.typedefs[name] = target

    def resolve_typedef(self, name: str) -> Optional[Type]:
        return self.typedefs.get(name)

    def get_or_create_struct(self, name: str) -> StructType:
        st = self.structs.get(name)
        if st is None:
            st = StructType(name=name)
            self.structs[name] = st
        return st

    def get_or_create_union(self, name: str) -> UnionType:
        un = self.unions.get(name)
        if un is None:
            un = UnionType(name=name)
            self.unions[name] = un
        return un

    def get_or_create_enum(self, name: str) -> EnumType:
        en = self.enums.get(name)
        if en is None:
            en = EnumType(name=name)
            self.enums[name] = en
        return en

    def ptr_to(self, target: Type) -> PointerType:
        return PointerType(pointee=target)

    def usual_arithmetic_conversion(self, lhs: Type, rhs: Type) -> Type:
        """Compute C usual arithmetic conversion result type."""
        if lhs.kind == TypeKind.FLOAT or rhs.kind == TypeKind.FLOAT:
            lw = lhs.bit_width if isinstance(lhs, FloatType) else 0
            rw = rhs.bit_width if isinstance(rhs, FloatType) else 0
            return self.f64_t if max(lw, rw) >= 64 else self.f32_t

        if isinstance(lhs, EnumType):
            lhs = self.i32_t
        if isinstance(rhs, EnumType):
            rhs = self.i32_t

        if isinstance(lhs, BoolType):
            lhs = self.i32_t
        if isinstance(rhs, BoolType):
            rhs = self.i32_t

        if isinstance(lhs, IntType) and isinstance(rhs, IntType):
            lw = max(32, lhs.bit_width)
            rw = max(32, rhs.bit_width)
            width = max(lw, rw)
            if lw == rw:
                signed = lhs.signed and rhs.signed
            elif lw > rw:
                signed = lhs.signed
            else:
                signed = rhs.signed
            if width == 32:
                return self.i32_t if signed else self.u32_t
            return self.i64_t if signed else self.u64_t

        return lhs

    def is_compatible(self, expected: Type, actual: Type) -> bool:
        """Check whether actual type can be assigned/converted to expected type in SysC."""
        if expected == actual:
            return True
        if expected.kind == TypeKind.POINTER and actual.kind == TypeKind.POINTER:
            ep = expected  # type: ignore[assignment]
            ap = actual  # type: ignore[assignment]
            assert isinstance(ep, PointerType) and isinstance(ap, PointerType)
            if ep.pointee.kind == TypeKind.VOID or ap.pointee.kind == TypeKind.VOID:
                return True
            return self.is_compatible(ep.pointee, ap.pointee)
        if expected.kind == TypeKind.POINTER and actual.kind == TypeKind.ARRAY:
            assert isinstance(expected, PointerType) and isinstance(actual, ArrayType)
            if expected.pointee.kind == TypeKind.VOID:
                return True
            return self.is_compatible(expected.pointee, actual.element)
        if expected.is_arithmetic() and actual.is_arithmetic():
            return True
        if expected.kind == TypeKind.ATOMIC and isinstance(expected, AtomicType):
            return self.is_compatible(expected.value_type, actual)
        if actual.kind == TypeKind.ATOMIC and isinstance(actual, AtomicType):
            return self.is_compatible(expected, actual.value_type)
        return False
