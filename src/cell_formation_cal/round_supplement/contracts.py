"""Contracts for round-scoped supplementary reporting and effective grade settlement."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RoundStatus(str, Enum):
    """Lifecycle status of a formation round within a lot."""

    OPEN = "OPEN"
    FINALIZED = "FINALIZED"
    SUPPLEMENTED = "SUPPLEMENTED"


class GradeLifecycle(str, Enum):
    """Lifecycle state of a cell grade revision."""

    EFFECTIVE = "EFFECTIVE"
    REVOKED = "REVOKED"
    SUPERSEDED = "SUPERSEDED"


class ReleaseState(str, Enum):
    """Release maturity of an effective round grade.

    ``EARLY`` grades are issued as soon as same-round evidence arrives so sorting can
    flow without waiting for the whole round; ``RELEASED`` grades were explicitly
    finalized against the complete same-round evidence set. Every grade is always
    computed exclusively from records tagged with its own round.
    """

    EARLY = "EARLY"
    RELEASED = "RELEASED"


# Accepted grade bins in canonical display order.
GRADE_BINS: tuple[str, ...] = ("A+", "A", "B", "HOLD", "SCRAP")
GOOD_GRADES: frozenset[str] = frozenset({"A+", "A"})
USABLE_GRADES: frozenset[str] = frozenset({"A+", "A", "B"})


def empty_grade_counts() -> dict[str, int]:
    return {grade: 0 for grade in GRADE_BINS}


def build_yield(counts: dict[str, int], total: int | None = None) -> dict[str, object]:
    """Build deterministic batch yield statistics from effective grade counts."""
    if total is None:
        total = sum(int(counts.get(grade, 0)) for grade in GRADE_BINS)
    good = sum(int(counts.get(grade, 0)) for grade in GOOD_GRADES)
    usable = sum(int(counts.get(grade, 0)) for grade in USABLE_GRADES)
    return {
        "total": total,
        "good_count": good,
        "usable_count": usable,
        "good_grades": ["A+", "A"],
        "yield_rate": round(good / total, 6) if total else 0.0,
        "usable_yield_rate": round(usable / total, 6) if total else 0.0,
    }


@dataclass(frozen=True)
class RoundGradeView:
    """Current effective grade view for one cell within a round."""

    revision_key: str
    lot_id: str
    round_id: str
    cell_id: str
    sequence_no: int
    baseline_version: int
    grade: str
    lifecycle: str = GradeLifecycle.EFFECTIVE.value
    release_state: str = ReleaseState.EARLY.value
    released: bool = False
    confidence: float = 0.0
    top_probability: float = 0.0
    drift_level: str = "NONE"
    is_ood: bool = False
    tail_preserved: bool = False
    reason_codes: tuple[str, ...] = ()
    revision: int = 1
    evidence_hash: str = ""
    revoke_reason: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "revision_key": self.revision_key,
            "decision_key": self.revision_key,
            "lot_id": self.lot_id,
            "round_id": self.round_id,
            "cell_id": self.cell_id,
            "sequence_no": self.sequence_no,
            "baseline_version": self.baseline_version,
            "grade": self.grade,
            "effective_grade": self.grade,
            "current_grade": self.grade,
            "lifecycle": self.lifecycle,
            "status": self.lifecycle,
            "release_state": self.release_state,
            "released": self.released,
            "invalidated": self.lifecycle == GradeLifecycle.REVOKED.value,
            "confidence": round(self.confidence, 6),
            "top_probability": round(self.top_probability, 6),
            "drift_level": self.drift_level,
            "is_ood": self.is_ood,
            "tail_preserved": self.tail_preserved,
            "reason_codes": list(self.reason_codes),
            "revision": self.revision,
            "evidence_hash": self.evidence_hash,
            "revoke_reason": self.revoke_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class RevokedGrade:
    """Audit entry for an original grade withdrawn by a late conflicting record."""

    lot_id: str
    round_id: str
    cell_id: str
    old_revision_key: str
    old_grade: str
    new_grade: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "round_id": self.round_id,
            "cell_id": self.cell_id,
            "old_revision_key": self.old_revision_key,
            "old_grade": self.old_grade,
            "new_grade": self.new_grade,
            "reason": self.reason,
        }


@dataclass
class RoundSubmissionResult:
    """Structured outcome of a round report / supplementary submission."""

    lot_id: str
    round_id: str
    baseline_version: int
    round_status: str
    received: int
    accepted: int
    quarantined: int
    replayed: int
    new_revisions: int
    watermark_ts: float
    decisions: list[dict[str, object]] = field(default_factory=list)
    revoked: list[dict[str, object]] = field(default_factory=list)
    round_summary: dict[str, object] = field(default_factory=dict)
    shrinkage: dict[str, object] = field(default_factory=dict)
    drift: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "round_id": self.round_id,
            "baseline_version": self.baseline_version,
            "round_status": self.round_status,
            "round": self.round_summary,
            "yield": self.round_summary.get("yield", {}),
            "ingest": {
                "accepted": self.accepted,
                "late_accepted": 0,
                "duplicates": self.replayed,
                "quarantined": self.quarantined,
                "dropped_too_late": 0,
                "evicted_overflow": 0,
                "watermark_ts": self.watermark_ts,
            },
            "received": self.received,
            "replayed": self.replayed,
            "new_revisions": self.new_revisions,
            "quarantined_count": self.quarantined,
            "revoked": self.revoked,
            "shrinkage": self.shrinkage,
            "drift": self.drift,
            "decisions": self.decisions,
        }
