"""Unit tests for lot_drift sliding-window detection, empty bins, and degenerate lots."""

from __future__ import annotations

import math
import random
import unittest

from cell_formation_cal.lot_drift import (
    DriftAlertLevel,
    DriftConfig,
    DriftErrorCode,
    LotDriftDetector,
    compute_smoothed_psi_and_js,
)
from cell_formation_cal.scale_bridge import NormalizedCellFeatures


class TestLotDrift(unittest.TestCase):
    def _feat(self, idx: int, z_ir: float, z_ocv: float, z_cap: float, lot: str = "LOT-D", ver: int = 1) -> NormalizedCellFeatures:
        return NormalizedCellFeatures(
            cell_id=f"D-{idx}",
            lot_id=lot,
            line_id="LINE-A",
            baseline_version=ver,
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

    def test_empty_bins_produce_finite_smoothed_psi_and_js(self) -> None:
        psi, js, empty_bins = compute_smoothed_psi_and_js([0.1, 0.2, 0.15, 0.05], num_bins=8, smoothing_alpha=0.5)
        self.assertGreater(empty_bins, 0)
        self.assertTrue(math.isfinite(psi) and psi >= 0.0)
        self.assertTrue(math.isfinite(js) and js >= 0.0)

    def test_nominal_gaussian_lot_stays_at_none_alert(self) -> None:
        rng = random.Random(7)
        detector = LotDriftDetector(DriftConfig(baseline_version=1, window_size=64, min_samples_for_alert=8))
        assessment = None
        for i in range(48):
            assessment = detector.observe(
                self._feat(i, rng.gauss(0.0, 0.9), rng.gauss(0.0, 0.9), rng.gauss(0.0, 0.9)),
                expected_baseline_version=1,
            )
        assert assessment is not None
        self.assertEqual(assessment.alert_level, DriftAlertLevel.NONE)
        self.assertLess(assessment.composite_score, detector.config.watch_threshold)

    def test_severe_shifted_lot_triggers_critical_alert(self) -> None:
        detector = LotDriftDetector(DriftConfig(baseline_version=1, window_size=32, min_samples_for_alert=6))
        assessment = None
        for i in range(16):
            jitter = ((i % 5) - 2) * 0.15
            assessment = detector.observe(
                self._feat(i, 2.8 + jitter, -2.5 + jitter, -2.6 + jitter),
                expected_baseline_version=1,
            )
        assert assessment is not None
        self.assertEqual(assessment.alert_level, DriftAlertLevel.CRITICAL)
        self.assertGreaterEqual(assessment.composite_score, detector.config.critical_threshold)

    def test_degenerate_constant_nominal_lot_avoids_false_critical_and_flags_watch(self) -> None:
        detector = LotDriftDetector(DriftConfig(baseline_version=1, window_size=32, min_samples_for_alert=6))
        assessment = None
        for i in range(12):
            assessment = detector.observe(self._feat(i, 0.0, 0.0, 0.0), expected_baseline_version=1)
        assert assessment is not None
        self.assertTrue(assessment.ir.is_degenerate_window)
        self.assertTrue(math.isfinite(assessment.composite_score))
        self.assertEqual(assessment.alert_level, DriftAlertLevel.WATCH)

    def test_sliding_window_is_bounded_and_recovers_after_shift_subsides(self) -> None:
        rng = random.Random(9)
        detector = LotDriftDetector(DriftConfig(baseline_version=1, window_size=12, min_samples_for_alert=6))
        for i in range(12):
            detector.observe(self._feat(i, 3.0, -3.0, -3.0))
        self.assertEqual(detector.get_latest_assessment("LOT-D").alert_level, DriftAlertLevel.CRITICAL)

        for i in range(12, 36):
            detector.observe(self._feat(i, rng.gauss(0.0, 0.8), rng.gauss(0.0, 0.8), rng.gauss(0.0, 0.8)))
        recovered = detector.get_latest_assessment("LOT-D")
        self.assertEqual(recovered.window_count, 12)
        self.assertIn(recovered.alert_level, (DriftAlertLevel.NONE, DriftAlertLevel.WATCH))

    def test_baseline_version_change_resets_stale_windows_and_guards_mismatch(self) -> None:
        detector = LotDriftDetector(DriftConfig(baseline_version=1))
        detector.observe(self._feat(1, 0.1, 0.1, 0.1, ver=1))
        detector.bind_baseline(DriftConfig(baseline_version=2), reset_windows=True)
        self.assertEqual(detector.get_latest_assessment("LOT-D").window_count, 0)
        with self.assertRaises(ValueError) as ctx:
            detector.observe(self._feat(2, 0.1, 0.1, 0.1, ver=1))
        self.assertIn(DriftErrorCode.BASELINE_VERSION_MISMATCH.value, str(ctx.exception))

    def test_retract_cell_removes_contaminated_sample_from_window(self) -> None:
        detector = LotDriftDetector(DriftConfig(baseline_version=1, min_samples_for_alert=6))
        for i in range(8):
            detector.observe(self._feat(i, 0.05 * (i % 3), -0.05 * (i % 3), 0.05 * (i % 3)))
        detector.observe(self._feat(99, 10.0, -10.0, -10.0))
        self.assertEqual(detector.get_latest_assessment("LOT-D").window_count, 9)
        removed = detector.retract_cell("LOT-D", "D-99")
        self.assertTrue(removed)
        self.assertEqual(detector.get_latest_assessment("LOT-D").window_count, 8)


if __name__ == "__main__":
    unittest.main()
