"""Unit tests for cohort_shrink low-sample lot shrinkage and selection-bias damping."""

from __future__ import annotations

import unittest

from cell_formation_cal.cohort_shrink import (
    CohortShrinkageEngine,
    PlantChannelPrior,
    PlantPriorSpec,
    ShrinkageMode,
)
from cell_formation_cal.welford_moments import LotMomentTracker, StreamingMoment


class TestCohortShrink(unittest.TestCase):
    def test_empty_lot_falls_back_cleanly_to_plant_prior(self) -> None:
        engine = CohortShrinkageEngine()
        tracker = LotMomentTracker("LOT-EMPTY")
        report = engine.shrink_cohort(tracker.profile())
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.ir.mode, ShrinkageMode.PRIOR_ONLY)
        self.assertAlmostEqual(report.ir.bias_adjusted_mean, engine.prior_spec.ir.prior_mean, places=9)
        self.assertAlmostEqual(report.cap.shrunk_std, engine.prior_spec.cap.prior_std, places=9)

    def test_sparse_cohort_pulls_noisy_mean_strongly_toward_plant_prior(self) -> None:
        engine = CohortShrinkageEngine()
        tracker = LotMomentTracker("LOT-SPARSE")
        tracker.update(0.310, 3.210, 271.0)
        tracker.update(0.320, 3.200, 270.0)
        report = engine.shrink_cohort(tracker.profile())

        self.assertLess(report.ir.shrinkage_weight, 0.25)
        self.assertGreater(report.ir.bias_adjusted_mean, engine.prior_spec.ir.prior_mean)
        self.assertLess(report.ir.bias_adjusted_mean, report.ir.raw_mean)
        self.assertLess(abs(report.cap.bias_adjusted_mean - engine.prior_spec.cap.prior_mean), abs(report.cap.raw_mean - engine.prior_spec.cap.prior_mean))

    def test_large_cohort_converges_toward_empirical_lot_mean(self) -> None:
        engine = CohortShrinkageEngine()
        tracker = LotMomentTracker("LOT-LARGE")
        for i in range(400):
            jitter = ((i % 7) - 3) * 0.001
            tracker.update(0.265 + jitter, 3.285 + jitter, 286.0 + jitter * 50.0)
        report = engine.shrink_cohort(tracker.profile())
        self.assertGreater(report.ir.shrinkage_weight, 0.90)
        self.assertAlmostEqual(report.ir.bias_adjusted_mean, report.ir.raw_mean, delta=0.002)

    def test_noisy_small_sample_gets_stronger_shrinkage_than_tight_small_sample(self) -> None:
        engine = CohortShrinkageEngine()
        prior = engine.prior_spec.cap

        tight = StreamingMoment()
        tight.update_many([285.0, 285.1, 284.9, 285.0])
        noisy = StreamingMoment()
        noisy.update_many([270.0, 300.0, 275.0, 295.0])

        est_tight = engine.shrink_channel(tight.snapshot(), prior)
        est_noisy = engine.shrink_channel(noisy.snapshot(), prior)
        self.assertEqual(est_noisy.mode, ShrinkageMode.VARIANCE_ADAPTIVE)
        self.assertLess(est_noisy.shrinkage_weight, est_tight.shrinkage_weight)

    def test_selection_bias_gamma_dampens_early_ramp_deviation(self) -> None:
        engine = CohortShrinkageEngine()
        m = StreamingMoment()
        m.update_many([290.0, 291.0, 289.5])
        est_no_damp = engine.shrink_channel(m.snapshot(), engine.prior_spec.cap, selection_bias_gamma=0.0)
        est_damped = engine.shrink_channel(m.snapshot(), engine.prior_spec.cap, selection_bias_gamma=0.5)
        self.assertEqual(est_no_damp.shrunk_mean, est_no_damp.bias_adjusted_mean)
        self.assertLess(
            abs(est_damped.bias_adjusted_mean - engine.prior_spec.cap.prior_mean),
            abs(est_no_damp.bias_adjusted_mean - engine.prior_spec.cap.prior_mean),
        )

    def test_invalid_prior_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            PlantChannelPrior("ir", 0.24, 0.0)
        with self.assertRaises(ValueError):
            PlantChannelPrior("ir", 0.24, 0.01, prior_strength=-1.0)
        with self.assertRaises(ValueError):
            PlantPriorSpec(
                baseline_version=1,
                ir=PlantChannelPrior("ir", 0.24, 0.01),
                ocv=PlantChannelPrior("ocv", 3.3, 0.01),
                cap=PlantChannelPrior("cap", 282.0, 2.0),
                selection_bias_gamma=1.5,
            )

    def test_minimum_lot_size_estimator_and_multi_cohort_blend(self) -> None:
        engine = CohortShrinkageEngine()
        min_n = engine.estimate_minimum_lot_size_for_weight(0.5)
        self.assertEqual(min_n, 16)
        t1 = LotMomentTracker("LOT-1")
        t2 = LotMomentTracker("LOT-2")
        t1.update(0.24, 3.30, 283.0)
        t2.update(0.25, 3.29, 281.0)
        blended = engine.blend_cross_cohort_means([t1.profile(), t2.profile()])
        self.assertEqual(set(blended.keys()), {"LOT-1", "LOT-2"})


if __name__ == "__main__":
    unittest.main()
