"""Idempotent grading decision arbiter balancing drift holdback and tail good cell retention."""

from __future__ import annotations

import hashlib

from ..cell_ingest.contracts import CanonicalCellRecord
from ..grade_calibrator.contracts import GradeProbabilityResult
from ..lot_drift.contracts import DriftAlertLevel, LotDriftAssessment
from .contracts import (
    ArbiterReason,
    CellGrade,
    GradingDecision,
    GradingPolicy,
)


def make_decision_key(lot_id: str, cell_id: str, sequence_no: int, baseline_version: int) -> str:
    """Derive a deterministic idempotency key for a cell grading decision."""
    payload = f"{lot_id}|{cell_id}|{sequence_no}|v{baseline_version}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


class BinningArbiterService:
    """Evaluates cell grading decisions bound to baseline version with idempotent caching."""

    def __init__(self, policy: GradingPolicy | None = None) -> None:
        self._policy = policy or GradingPolicy()
        self._decisions: dict[str, GradingDecision] = {}

    @property
    def policy(self) -> GradingPolicy:
        return self._policy

    @property
    def baseline_version(self) -> int:
        return self._policy.baseline_version

    def bind_baseline(self, policy: GradingPolicy) -> None:
        """Bind arbiter thresholds to a new or rolled-back baseline version."""
        self._policy = policy

    def decide_quarantined(
        self,
        record: CanonicalCellRecord,
        drift_level: DriftAlertLevel = DriftAlertLevel.NONE,
    ) -> GradingDecision:
        """Issue an idempotent HOLD decision for records with missing or faulty sensor channels."""
        key = make_decision_key(record.lot_id, record.cell_id, record.sequence_no, self._policy.baseline_version)
        existing = self._decisions.get(key)
        if existing is not None and not existing.invalidated:
            return existing

        reasons: list[ArbiterReason] = []
        if record.has_sensor_fault:
            reasons.append(ArbiterReason.QUARANTINED_SENSOR_FAULT)
        if record.has_missing_channel:
            reasons.append(ArbiterReason.QUARANTINED_MISSING_CHANNEL)
        if not reasons:
            reasons.append(ArbiterReason.LOW_CONFIDENCE_HOLD)

        decision = GradingDecision(
            decision_key=key,
            cell_id=record.cell_id,
            lot_id=record.lot_id,
            line_id=record.line_id,
            sequence_no=record.sequence_no,
            baseline_version=self._policy.baseline_version,
            grade=CellGrade.HOLD,
            confidence=0.0,
            top_probability=0.0,
            drift_level=drift_level.value,
            is_ood=False,
            tail_preserved=False,
            invalidated=False,
            reason_codes=tuple(reasons),
        )
        self._decisions[key] = decision
        return decision

    def decide_cell(
        self,
        record: CanonicalCellRecord,
        calibration: GradeProbabilityResult,
        drift: LotDriftAssessment,
    ) -> GradingDecision:
        """Assign an idempotent cell bin balancing drift holdback and high-margin cell retention."""
        if not record.is_complete_valid:
            return self.decide_quarantined(record, drift.alert_level)

        active_ver = self._policy.baseline_version
        key = make_decision_key(record.lot_id, record.cell_id, record.sequence_no, active_ver)
        existing = self._decisions.get(key)
        if existing is not None and not existing.invalidated:
            return existing

        if calibration.baseline_version != active_ver or drift.baseline_version != active_ver:
            decision = GradingDecision(
                decision_key=key,
                cell_id=record.cell_id,
                lot_id=record.lot_id,
                line_id=record.line_id,
                sequence_no=record.sequence_no,
                baseline_version=active_ver,
                grade=CellGrade.HOLD,
                confidence=calibration.confidence,
                top_probability=calibration.top_probability,
                drift_level=drift.alert_level.value,
                is_ood=calibration.is_ood,
                tail_preserved=False,
                invalidated=True,
                reason_codes=(ArbiterReason.BASELINE_VERSION_STALE,),
            )
            self._decisions[key] = decision
            return decision

        p = self._policy
        probs = calibration.probabilities
        p_a_plus = probs.get("A+", 0.0)
        p_a = probs.get("A", 0.0)
        p_b = probs.get("B", 0.0)
        p_scrap = probs.get("SCRAP", 0.0)
        p_a_or_better = p_a_plus + p_a
        p_usable = p_a_or_better + p_b

        reasons: list[ArbiterReason] = []
        tail_preserved = False

        if p_scrap >= p.scrap_min_prob or calibration.top_grade == "SCRAP":
            grade = CellGrade.SCRAP
            reasons.append(ArbiterReason.SCRAP_LIMIT_EXCEEDED)
        elif calibration.is_ood:
            grade = CellGrade.HOLD
            reasons.append(ArbiterReason.OOD_CELL_FLAG)
        else:
            if p_a_plus >= p.a_plus_min_prob and calibration.confidence >= p.min_confidence_for_release:
                base_grade = CellGrade.A_PLUS
            elif p_a_or_better >= p.a_min_prob and calibration.confidence >= p.min_confidence_for_release:
                base_grade = CellGrade.A
            elif p_usable >= p.b_min_prob and calibration.confidence >= (p.min_confidence_for_release * 0.8):
                base_grade = CellGrade.B
            else:
                base_grade = CellGrade.HOLD
                reasons.append(ArbiterReason.LOW_CONFIDENCE_HOLD)

            grade = base_grade
            strong_tail = (
                p_a_plus >= p.tail_guard_min_prob
                and calibration.margin_top2 >= p.tail_guard_min_margin
                and calibration.confidence >= p.min_confidence_for_release
            )
            solid_good_tail = (
                base_grade in (CellGrade.A_PLUS, CellGrade.A)
                and p_a_or_better >= p.tail_guard_min_prob
                and calibration.margin_top2 >= (p.tail_guard_min_margin * 0.75)
            )

            if drift.alert_level == DriftAlertLevel.WARNING:
                if strong_tail or solid_good_tail:
                    tail_preserved = True
                    reasons.append(ArbiterReason.TAIL_GOOD_CELL_PRESERVED)
                else:
                    grade = CellGrade.HOLD
                    reasons.append(ArbiterReason.DRIFT_HOLDBACK_BORDERLINE)
            elif drift.alert_level == DriftAlertLevel.CRITICAL:
                if strong_tail and calibration.confidence >= 0.65:
                    grade = CellGrade.A
                    tail_preserved = True
                    reasons.append(ArbiterReason.TAIL_GOOD_CELL_PRESERVED)
                else:
                    grade = CellGrade.HOLD
                    reasons.append(ArbiterReason.DRIFT_CRITICAL_HOLDBACK)
            elif grade != CellGrade.HOLD:
                reasons.append(ArbiterReason.NOMINAL_PASS)

        decision = GradingDecision(
            decision_key=key,
            cell_id=record.cell_id,
            lot_id=record.lot_id,
            line_id=record.line_id,
            sequence_no=record.sequence_no,
            baseline_version=active_ver,
            grade=grade,
            confidence=calibration.confidence,
            top_probability=calibration.top_probability,
            drift_level=drift.alert_level.value,
            is_ood=calibration.is_ood,
            tail_preserved=tail_preserved,
            invalidated=False,
            reason_codes=tuple(dict.fromkeys(reasons)),
        )
        self._decisions[key] = decision
        return decision

    def invalidate_for_rollback(self, target_version: int) -> list[str]:
        """Invalidate all cached decisions whose baseline version differs from target_version."""
        invalidated_keys: list[str] = []
        for key, dec in list(self._decisions.items()):
            if not dec.invalidated and dec.baseline_version != target_version:
                self._decisions[key] = dec.mark_invalidated(ArbiterReason.INVALIDATED_BY_ROLLBACK)
                invalidated_keys.append(key)
        return invalidated_keys

    def invalidate_lot(
        self,
        lot_id: str,
        reason: ArbiterReason = ArbiterReason.INVALIDATED_BY_RETRACTION,
    ) -> list[str]:
        """Invalidate cached active decisions belonging to a lot after late-sample retraction."""
        invalidated_keys: list[str] = []
        for key, dec in list(self._decisions.items()):
            if dec.lot_id == lot_id and not dec.invalidated:
                self._decisions[key] = dec.mark_invalidated(reason)
                invalidated_keys.append(key)
        return invalidated_keys

    def list_lot_decisions(self, lot_id: str, include_invalidated: bool = False) -> list[GradingDecision]:
        """Return cached decisions for a lot sorted deterministically by (sequence_no, cell_id)."""
        items = [
            dec
            for dec in self._decisions.values()
            if dec.lot_id == lot_id and (include_invalidated or not dec.invalidated)
        ]
        items.sort(key=lambda d: (d.sequence_no, d.cell_id, d.baseline_version))
        return items

    def summarize_lot_grades(self, lot_id: str) -> dict[str, int]:
        """Count active decisions per grade bin for a lot."""
        counts = {g.value: 0 for g in CellGrade}
        for dec in self.list_lot_decisions(lot_id, include_invalidated=False):
            counts[dec.grade.value] += 1
        return counts
