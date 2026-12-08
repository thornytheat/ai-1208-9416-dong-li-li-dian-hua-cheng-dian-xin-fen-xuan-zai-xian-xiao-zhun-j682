"""Unit tests for grade_calibrator overflow-safe probabilities and OOD detection."""

from __future__ import annotations

import math
import unittest

from cell_formation_cal.grade_calibrator import (
    CalibrationParams,
    CalibratorErrorCode,
    GradeCalibratorService,
    safe_entropy,
    stable_sigmoid,
    stable_softmax,
)
from cell_formation_cal.scale_bridge import NormalizedCellFeatures


class TestGradeCalibrator(unittest.TestCase):
    def _make_features(self, z_ir: float, z_ocv: float, z_cap: float, version: int = 1) -> NormalizedCellFeatures:
        return NormalizedCellFeatures(
            cell_id="C-1",
            lot_id="LOT-CAL",
            line_id="LINE-A",
            baseline_version=version,
            ir_temp_comp=0.245,
            ocv_temp_comp=3.295,
            cap_temp_comp=282.5,
            z_ir=z_ir,
            z_ocv=z_ocv,
            z_cap=z_cap,
            bridged_ir_mohm=0.245,
            bridged_ocv_v=3.295,
            bridged_cap_ah=282.5,
            degenerate_channels=(),
        )

    def test_extreme_logits_softmax_never_overflows_or_underflows_to_nan(self) -> None:
        probs_hi = stable_softmax({"A+": 1e6, "A": 1e6 - 1.0, "B": -1e6, "SCRAP": -1e6}, temperature=1.0)
        self.assertAlmostEqual(sum(probs_hi.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs_hi.values()))
        self.assertGreater(probs_hi["A+"], probs_hi["A"])
        self.assertEqual(probs_hi["SCRAP"], 0.0)

        probs_lo = stable_softmax({"A+": -1e6, "A": -1e6, "B": -1e6, "SCRAP": -1e6}, temperature=0.5)
        self.assertAlmostEqual(sum(probs_lo.values()), 1.0, places=12)
        for p in probs_lo.values():
            self.assertAlmostEqual(p, 0.25, places=12)

    def test_stable_sigmoid_handles_extreme_positive_and_negative_inputs(self) -> None:
        self.assertEqual(stable_sigmoid(1e6), 1.0)
        self.assertEqual(stable_sigmoid(-1e6), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=12)
        with self.assertRaises(ValueError):
            stable_sigmoid(float("nan"))

    def test_high_quality_cell_scores_a_plus_with_high_confidence(self) -> None:
        svc = GradeCalibratorService(CalibrationParams(baseline_version=1))
        feat = self._make_features(z_ir=-1.2, z_ocv=1.1, z_cap=1.3)
        res = svc.calibrate_cell(feat, expected_baseline_version=1)
        self.assertEqual(res.top_grade, "A+")
        self.assertGreater(res.probabilities["A+"], 0.75)
        self.assertFalse(res.is_ood)
        self.assertGreater(res.confidence, 0.70)

    def test_severe_outlier_flags_ood_and_elevates_scrap(self) -> None:
        svc = GradeCalibratorService(CalibrationParams(baseline_version=1, ood_z_threshold=4.0))
        feat = self._make_features(z_ir=5.0, z_ocv=-4.0, z_cap=-4.5)
        res = svc.calibrate_cell(feat, expected_baseline_version=1)
        self.assertTrue(res.is_ood)
        self.assertGreater(res.ood_distance, 4.0)
        self.assertEqual(res.top_grade, "SCRAP")

    def test_baseline_version_mismatch_is_rejected(self) -> None:
        svc = GradeCalibratorService(CalibrationParams(baseline_version=2))
        feat_v1 = self._make_features(0.0, 0.0, 0.0, version=1)
        with self.assertRaises(ValueError) as ctx:
            svc.calibrate_cell(feat_v1)
        self.assertIn(CalibratorErrorCode.BASELINE_VERSION_MISMATCH.value, str(ctx.exception))

    def test_safe_entropy_and_batch_summary(self) -> None:
        self.assertEqual(safe_entropy({"A+": 1.0, "A": 0.0, "B": 0.0, "SCRAP": 0.0}), 0.0)
        svc = GradeCalibratorService(CalibrationParams(baseline_version=1))
        r1 = svc.calibrate_cell(self._make_features(-1.0, 1.0, 1.0))
        r2 = svc.calibrate_cell(self._make_features(5.0, -5.0, -5.0))
        summary = svc.summarize_batch([r1, r2])
        self.assertEqual(summary.sample_count, 2)
        self.assertEqual(summary.ood_count, 1)
        self.assertAlmostEqual(summary.ood_rate, 0.5, places=6)

    def test_invalid_temperature_raises_typed_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            CalibrationParams(baseline_version=1, temperature=0.0)
        self.assertIn(CalibratorErrorCode.INVALID_TEMPERATURE.value, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
