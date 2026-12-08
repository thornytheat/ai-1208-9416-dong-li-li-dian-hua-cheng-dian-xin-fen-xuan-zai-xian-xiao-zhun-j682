"""Data contracts for versioned baseline persistence, rollback, and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RegistryErrorCode(str, Enum):
    """Typed errors raised by baseline and decision ledger storage."""

    OPTIMISTIC_LOCK_CONFLICT = "REGISTRY_OPTIMISTIC_LOCK_CONFLICT"
    BASELINE_NOT_FOUND = "REGISTRY_BASELINE_NOT_FOUND"
    INVALID_BASELINE_PAYLOAD = "REGISTRY_INVALID_BASELINE_PAYLOAD"


class BaselineVersionConflictError(RuntimeError):
    """Raised when optimistic version check fails on baseline publication."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.error_code = RegistryErrorCode.OPTIMISTIC_LOCK_CONFLICT
        super().__init__(
            f"{self.error_code.value}: expected_version={expected_version} actual_version={actual_version}"
        )


@dataclass(frozen=True)
class BaselineRecord:
    """Versioned calibration baseline and grading threshold bundle."""

    version: int
    name: str
    is_active: bool
    created_at: float
    notes: str
    payload: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "name": self.name,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "notes": self.notes,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class RollbackResult:
    """Audit outcome of rolling back to an earlier baseline version."""

    previous_version: int
    active_version: int
    invalidated_decisions: int
    cleared_drift_lots: int

    def to_dict(self) -> dict[str, object]:
        return {
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "invalidated_decisions": self.invalidated_decisions,
            "cleared_drift_lots": self.cleared_drift_lots,
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Structured throughput, latency, and peak memory metrics for CLI bench."""

    items: int
    elapsed_ms: float
    throughput_per_sec: float
    p95_batch_ms: float
    peak_memory_bytes: int
    journal_mode: str
    decisions_recorded: int

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_per_sec": round(self.throughput_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_bytes": self.peak_memory_bytes,
            "journal_mode": self.journal_mode,
            "decisions_recorded": self.decisions_recorded,
        }


@dataclass(frozen=True)
class FuzzReport:
    """Structured invariant and resilience check report for CLI fuzz."""

    seed: int
    rounds: int
    all_passed: bool
    order_permutation_max_err: float
    affine_shift_max_err: float
    huge_offset_variance_err: float
    extreme_logit_failures: int
    dead_sensor_quarantined: int
    degenerate_lot_failures: int
    checks: dict[str, bool]

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "rounds": self.rounds,
            "all_passed": self.all_passed,
            "order_permutation_max_err": self.order_permutation_max_err,
            "affine_shift_max_err": self.affine_shift_max_err,
            "huge_offset_variance_err": self.huge_offset_variance_err,
            "extreme_logit_failures": self.extreme_logit_failures,
            "dead_sensor_quarantined": self.dead_sensor_quarantined,
            "degenerate_lot_failures": self.degenerate_lot_failures,
            "checks": dict(self.checks),
        }
