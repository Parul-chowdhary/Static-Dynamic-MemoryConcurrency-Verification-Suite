"""Abstract Interpretation Engine for MemConVerify.

Provides non-relational, relational, heap, and concurrency abstract domains
along with a Bourdoncle WTO chaotic fixpoint engine and k-CFA interprocedural
abstract interpreter over Custom SSA IR.
"""

from .bitmask import (
    BitmaskDomain,
    BitmaskSignInterval,
    SignBits,
    SignDomain,
    reduce_bitmask_sign_interval,
)
from .concurrency_domain import (
    AtomicPubState,
    ConcurrencyDomain,
    EscapeState,
    LockHoldInfo,
    LockMode,
    LocksetDomain,
    ThreadInfo,
    ThreadLifecycle,
)
from .congruence import CongruenceDomain, StridedInterval, extended_gcd
from .fixpoint import AbstractInterpResult, AbstractInterpreter, FunctionSummary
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
    Bound,
    Interval,
    OverflowStatus,
    TernaryTruth,
)
from .lattice import (
    AbstractDomain,
    FlatDomain,
    FunctionalEnv,
    MaySetDomain,
    MustSetDomain,
    ReducedProductDomain,
    TraceKey,
    TracePartitionDomain,
    TraceToken,
)
from .octagon import OctagonDomain
from .transfer import (
    AbstractState,
    AbstractTransformer,
    ScalarValue,
    SingleAbstractState,
    TransferContext,
)

__all__ = [
    "AbstractDomain",
    "AbstractInterpResult",
    "AbstractInterpreter",
    "AbstractMemValue",
    "AbstractPtr",
    "AbstractState",
    "AbstractTransformer",
    "AllocSiteState",
    "AtomicPubState",
    "BitmaskDomain",
    "BitmaskSignInterval",
    "Bound",
    "Cardinality",
    "ConcurrencyDomain",
    "CongruenceDomain",
    "DEFAULT_THRESHOLDS",
    "EscapeState",
    "FlatDomain",
    "FunctionSummary",
    "FunctionalEnv",
    "HeapDomain",
    "HeapHazard",
    "InitState",
    "Interval",
    "LockHoldInfo",
    "LockMode",
    "LocksetDomain",
    "MaySetDomain",
    "MustSetDomain",
    "NEG_INF",
    "Nullability",
    "OctagonDomain",
    "OverflowStatus",
    "OwnershipState",
    "POS_INF",
    "PtrTarget",
    "ReducedProductDomain",
    "ScalarValue",
    "SignBits",
    "SignDomain",
    "SingleAbstractState",
    "StridedInterval",
    "TernaryTruth",
    "ThreadInfo",
    "ThreadLifecycle",
    "TraceKey",
    "TracePartitionDomain",
    "TraceToken",
    "TransferContext",
    "TypestateFlag",
    "extended_gcd",
    "reduce_bitmask_sign_interval",
]
