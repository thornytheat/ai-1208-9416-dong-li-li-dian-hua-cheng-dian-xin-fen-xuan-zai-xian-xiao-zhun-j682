"""Unit tests for binning_arbiter drift-vs-tail balance, idempotency, and rollback invalidation."""

from __future__ import annotations

import unittest

from cell_formation_cal.binning_arbiter import (
    ArbiterReason,
    BinningArbiterService,
    CellGrade,
    GradingPolicy,
)
from cell_formation_cal.cell_ingest import CellTelemetryIngestor
from cell_formation_cal.grade_calibrator import GradeProbabilityResult
from cell_formation_cal.lot_drift import ChannelDriftMetric, DriftAlertLevel, LotDriftAssessment


class TestBinningArbiter(unittest.TestCase):
    def _record(self, cell_id: str = "C-1", seq: int = 1, ir_val: object = 0.24):
        ingestor = CellTelemetryIngestor()
        rec, _ = ingestor.ingest_record(
            {
                "cell_id": cell_id,
                "lot_id": "LOT-ARB",
                "line_id": "LINE-A",
                "event_ts": 100.0 + seq,
                "sequence_no": seq,
                "ir_value": ir_val,
                "ocv_value": 3.298,
                "cap_value": 284.0,
            }
        )
        return rec

    def _drift(self, level: DriftAlertLevel, version: int = 1) -> LotDriftAssessment:
        ch = ChannelDriftMetric("ir", 16, 0.05, 0.02, 0.0, 1.0, 0, False)
        return LotDriftAssessment("LOT-ARB", version, 16, level, 0.1, ch, ch, ch, ())

    def _cal(
        self,
        cell_id: str = "C-1",
        probs: dict[str, float] | None = None,
        confidence: float = 0.85,
        margin: float = 0.55,
        is_ood: bool = False,
        version: int = 1,
    ) -> GradeProbabilityResult:
        p = probs or {"A+": 0.82, "A": 0.12, "B": 0.05, "SCRAP": 0.01}
        top_grade = max(p.items(), key=lambda kv: kv[1])[0]
        return GradeProbabilityResult(
            cell_id=cell_id,
            lot_id="LOT-ARB",
            baseline_version=version,
            quality_index=2.5,
            raw_logits=p,
            probabilities=p,
            top_grade=top_grade,
            top_probability=p[top_grade],
            margin_top2=margin,
            confidence=confidence,
            entropy=0.4,
            ood_distance=5.5 if is_ood else 1.1,
            is_ood=is_ood,
        )

    def test_nominal_strong_cell_receives_a_plus_and_is_idempotent(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))
        rec = self._record("C-NOM", seq=1)
        cal = self._cal("C-NOM")
        drift = self._drift(DriftAlertLevel.NONE, version=1)

        d1 = arbiter.decide_cell(rec, cal, drift)
        d2 = arbiter.decide_cell(rec, cal, drift)
        self.assertEqual(d1.grade, CellGrade.A_PLUS)
        self.assertEqual(d1.decision_key, d2.decision_key)
        self.assertEqual(d1, d2)

    def test_warning_drift_preserves_high_margin_tail_good_cell_but_holds_borderline(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))
        drift_warn = self._drift(DriftAlertLevel.WARNING, version=1)

        strong_dec = arbiter.decide_cell(
            self._record("C-GOOD", seq=1),
            self._cal("C-GOOD", probs={"A+": 0.85, "A": 0.10, "B": 0.04, "SCRAP": 0.01}, confidence=0.88, margin=0.75),
            drift_warn,
        )
        borderline_dec = arbiter.decide_cell(
            self._record("C-BORD", seq=2),
            self._cal("C-BORD", probs={"A+": 0.10, "A": 0.35, "B": 0.45, "SCRAP": 0.10}, confidence=0.52, margin=0.10),
            drift_warn,
        )

        self.assertEqual(strong_dec.grade, CellGrade.A_PLUS)
        self.assertTrue(strong_dec.tail_preserved)
        self.assertIn(ArbiterReason.TAIL_GOOD_CELL_PRESERVED, strong_dec.reason_codes)

        self.assertEqual(borderline_dec.grade, CellGrade.HOLD)
        self.assertFalse(borderline_dec.tail_preserved)
        self.assertIn(ArbiterReason.DRIFT_HOLDBACK_BORDERLINE, borderline_dec.reason_codes)

    def test_critical_drift_holds_ordinary_cells_and_caps_ultra_tail_good_to_a(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))
        drift_crit = self._drift(DriftAlertLevel.CRITICAL, version=1)

        ultra_good = arbiter.decide_cell(
            self._record("C-ULTRA", seq=1),
            self._cal("C-ULTRA", probs={"A+": 0.88, "A": 0.09, "B": 0.02, "SCRAP": 0.01}, confidence=0.86, margin=0.79),
            drift_crit,
        )
        ordinary = arbiter.decide_cell(
            self._record("C-ORD", seq=2),
            self._cal("C-ORD", probs={"A+": 0.40, "A": 0.40, "B": 0.15, "SCRAP": 0.05}, confidence=0.60, margin=0.0),
            drift_crit,
        )
        self.assertEqual(ultra_good.grade, CellGrade.A)
        self.assertTrue(ultra_good.tail_preserved)
        self.assertEqual(ordinary.grade, CellGrade.HOLD)
        self.assertIn(ArbiterReason.DRIFT_CRITICAL_HOLDBACK, ordinary.reason_codes)

    def test_sensor_fault_and_missing_records_are_held_with_specific_reasons(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))
        d_fault = arbiter.decide_quarantined(self._record("C-FLT", seq=1, ir_val=-9999.0))
        d_miss = arbiter.decide_quarantined(self._record("C-MIS", seq=2, ir_val=None))
        self.assertEqual(d_fault.grade, CellGrade.HOLD)
        self.assertIn(ArbiterReason.QUARANTINED_SENSOR_FAULT, d_fault.reason_codes)
        self.assertEqual(d_miss.grade, CellGrade.HOLD)
        self.assertIn(ArbiterReason.QUARANTINED_MISSING_CHANNEL, d_miss.reason_codes)

    def test_ood_and_scrap_cells_route_to_hold_and_scrap_respectively(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))
        drift = self._drift(DriftAlertLevel.NONE, version=1)

        ood_dec = arbiter.decide_cell(
            self._record("C-OOD", seq=1),
            self._cal("C-OOD", probs={"A+": 0.60, "A": 0.20, "B": 0.15, "SCRAP": 0.05}, is_ood=True),
            drift,
        )
        scrap_dec = arbiter.decide_cell(
            self._record("C-SCRAP", seq=2),
            self._cal("C-SCRAP", probs={"A+": 0.01, "A": 0.04, "B": 0.10, "SCRAP": 0.85}, is_ood=True),
            drift,
        )
        self.assertEqual(ood_dec.grade, CellGrade.HOLD)
        self.assertIn(ArbiterReason.OOD_CELL_FLAG, ood_dec.reason_codes)
        self.assertEqual(scrap_dec.grade, CellGrade.SCRAP)
        self.assertIn(ArbiterReason.SCRAP_LIMIT_EXCEEDED, scrap_dec.reason_codes)

    def test_stale_baseline_version_marks_decision_invalidated_and_held(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=2))
        dec = arbiter.decide_cell(
            self._record("C-STALE", seq=1),
            self._cal("C-STALE", version=1),
            self._drift(DriftAlertLevel.NONE, version=2),
        )
        self.assertEqual(dec.grade, CellGrade.HOLD)
        self.assertTrue(dec.invalidated)
        self.assertIn(ArbiterReason.BASELINE_VERSION_STALE, dec.reason_codes)

    def test_rollback_and_retraction_invalidate_stale_cached_decisions(self) -> None:
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=2))
        arbiter.decide_cell(self._record("C-R1", seq=1), self._cal("C-R1", version=2), self._drift(DriftAlertLevel.NONE, version=2))
        arbiter.decide_cell(self._record("C-R2", seq=2), self._cal("C-R2", version=2), self._drift(DriftAlertLevel.NONE, version=2))
        self.assertEqual(len(arbiter.list_lot_decisions("LOT-ARB", include_invalidated=False)), 2)

        inv_keys = arbiter.invalidate_for_rollback(target_version=1)
        self.assertEqual(len(inv_keys), 2)
        self.assertEqual(len(arbiter.list_lot_decisions("LOT-ARB", include_invalidated=False)), 0)
        all_items = arbiter.list_lot_decisions("LOT-ARB", include_invalidated=True)
        self.assertTrue(all(d.invalidated for d in all_items))


if __name__ == "__main__":
    unittest.main()
