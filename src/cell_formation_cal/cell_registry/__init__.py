"""SQLite WAL baseline/decision registry, rollback store, and diagnostic helpers."""

from .contracts import (
    BaselineRecord,
    BaselineVersionConflictError,
    BenchMetrics,
    FuzzReport,
    RegistryErrorCode,
    RollbackResult,
)
from .service import (
    CellRegistryStore,
    default_baseline_payload,
    run_invariance_fuzz_suite,
    run_pipeline_benchmark,
)

__all__ = [
    "BaselineRecord",
    "BaselineVersionConflictError",
    "BenchMetrics",
    "CellRegistryStore",
    "FuzzReport",
    "RegistryErrorCode",
    "RollbackResult",
    "default_baseline_payload",
    "run_invariance_fuzz_suite",
    "run_pipeline_benchmark",
]
