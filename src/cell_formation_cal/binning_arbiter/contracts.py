"""Data contracts for idempotent cell binning arbitration and invalidation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class CellGrade(str, Enum):
    """Production cell sorting bins for battery formation lines."""

    A_PLUS = "A+"
    A = "A"
    B = "B"
    HOLD = "HOLD"
    SCRAP = "SCRAP"


class ArbiterReason(str, Enum):
    """Deterministic audit reason codes attached to grading decisions."""

    NOMINAL_PASS = "NOMINAL_PASS"
    QUARANTINED_MISSING_CHANNEL = "QUARANTINED_MISSING_CHANNEL"
    QUARANTINED_SENSOR_FAULT = "QUARANTINED_SENSOR_FAULT"
    OOD_CELL_FLAG = "OOD_CELL_FLAG"
    DRIFT_HOLDBACK_BORDERLINE = "DRIFT_HOLDBACK_BORDERLINE"
    DRIFT_CRITICAL_HOLDBACK = "DRIFT_CRITICAL_HOLDBACK"
    TAIL_GOOD_CELL_PRESERVED = "TAIL_GOOD_CELL_PRESERVED"
    LOW_CONFIDENCE_HOLD = "LOW_CONFIDENCE_HOLD"
    SCRAP_LIMIT_EXCEEDED = "SCRAP_LIMIT_EXCEEDED"
    BASELINE_VERSION_STALE = "BASELINE_VERSION_STALE"
    INVALIDATED_BY_ROLLBACK = "INVALIDATED_BY_ROLLBACK"
    INVALIDATED_BY_RETRACTION = "INVALIDATED_BY_RETRACTION"
    SUPERSEDED_BY_SUPPLEMENT = "SUPERSEDED_BY_SUPPLEMENT"
    INVALIDATED_BY_CONFLICTING_SUPPLEMENT = "INVALIDATED_BY_CONFLICTING_SUPPLEMENT"
    ROUND_EVIDENCE_MISMATCH = "ROUND_EVIDENCE_MISMATCH"


@dataclass(frozen=True)
class GradingPolicy:
    """Version-bound probability thresholds and drift holdback policy."""

    baseline_version: int = 1
    a_plus_min_prob: float = 0.55
    a_min_prob: float = 0.65
    b_min_prob: float = 0.50
    min_confidence_for_release: float = 0.42
    tail_guard_min_prob: float = 0.72
    tail_guard_min_margin: float = 0.30
    scrap_min_prob: float = 0.50

    def __post_init__(self) -> None:
        if self.baseline_version < 1:
            raise ValueError("baseline_version must be >= 1")
        for field_name in (
            "a_plus_min_prob",
            "a_min_prob",
            "b_min_prob",
            "min_confidence_for_release",
            "tail_guard_min_prob",
            "tail_guard_min_margin",
            "scrap_min_prob",
        ):
            val = getattr(self, field_name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must be within [0, 1], got {val}")


@dataclass(frozen=True)
class GradingDecision:
    """Idempotent, baseline-version-bound grading record for one cell."""

    decision_key: str
    cell_id: str
    lot_id: str
    line_id: str
    sequence_no: int
    baseline_version: int
    grade: CellGrade
    confidence: float
    top_probability: float
    drift_level: str
    is_ood: bool
    tail_preserved: bool
    invalidated: bool = False
    reason_codes: tuple[ArbiterReason, ...] = ()

    def mark_invalidated(self, reason: ArbiterReason) -> GradingDecision:
        updated_reasons = tuple(dict.fromkeys((*self.reason_codes, reason)))
        return replace(self, invalidated=True, reason_codes=updated_reasons)

    def to_dict(self) -> dict[str, object]:
        return {
            "decision_key": self.decision_key,
            "cell_id": self.cell_id,
            "lot_id": self.lot_id,
            "line_id": self.line_id,
            "sequence_no": self.sequence_no,
            "baseline_version": self.baseline_version,
            "grade": self.grade.value,
            "confidence": round(self.confidence, 6),
            "top_probability": round(self.top_probability, 6),
            "drift_level": self.drift_level,
            "is_ood": self.is_ood,
            "tail_preserved": self.tail_preserved,
            "invalidated": self.invalidated,
            "reason_codes": [r.value for r in self.reason_codes],
        }
