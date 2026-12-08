"""Unit tests for welford_moments streaming precision, Chan parallel merge, and retraction."""

from __future__ import annotations

import random
import unittest

from cell_formation_cal.welford_moments import (
    LotMomentTracker,
    StreamingCovariance,
    StreamingMoment,
    safe_z_score,
)


class TestWelfordMoments(unittest.TestCase):
    def test_huge_constant_offset_resists_catastrophic_cancellation(self) -> None:
        base = [1.0, 2.0, 3.0, 4.0, 5.0]
        offset = 1e12
        m_small = StreamingMoment()
        m_small.update_many(base)
        m_huge = StreamingMoment()
        m_huge.update_many([offset + x for x in base])

        self.assertAlmostEqual(m_small.variance, 2.0, places=12)
        self.assertAlmostEqual(m_huge.variance, 2.0, places=9)
        self.assertAlmostEqual(m_huge.sample_variance, 2.5, places=9)
        self.assertAlmostEqual(m_huge.mean - offset, 3.0, places=6)

    def test_chan_parallel_merge_is_order_and_batch_split_invariant(self) -> None:
        rng = random.Random(101)
        data = [rng.gauss(282.5, 3.7) for _ in range(120)]

        full = StreamingMoment()
        full.update_many(data)

        shuffled = list(data)
        rng.shuffle(shuffled)
        p1, p2, p3 = StreamingMoment(), StreamingMoment(), StreamingMoment()
        p1.update_many(shuffled[:17])
        p2.update_many(shuffled[17:73])
        p3.update_many(shuffled[73:])
        merged = p1.merge(p2).merge(p3)

        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=11)
        self.assertAlmostEqual(merged.variance, full.variance, places=11)
        self.assertAlmostEqual(merged.std, full.std, places=11)

    def test_zero_variance_safe_z_score_never_divides_by_zero(self) -> None:
        m = StreamingMoment()
        m.update_many([3.295] * 25)
        snap = m.snapshot()
        self.assertTrue(snap.is_degenerate)
        self.assertEqual(snap.std, 0.0)
        self.assertEqual(safe_z_score(3.295, snap), 0.0)
        self.assertEqual(safe_z_score(3.5, snap, clip_limit=8.0), 8.0)
        self.assertEqual(safe_z_score(3.0, snap, clip_limit=8.0), -8.0)

    def test_covariance_parallel_merge_and_zero_variance_correlation(self) -> None:
        xs = [0.22, 0.24, 0.25, 0.27, 0.29, 0.31]
        ys = [286.0, 284.0, 283.0, 281.0, 279.0, 277.0]
        full = StreamingCovariance()
        for x, y in zip(xs, ys):
            full.update(x, y)

        left = StreamingCovariance()
        right = StreamingCovariance()
        for x, y in zip(xs[:2], ys[:2]):
            left.update(x, y)
        for x, y in zip(xs[2:], ys[2:]):
            right.update(x, y)
        merged = left.merge(right).snapshot()
        full_snap = full.snapshot()

        self.assertAlmostEqual(merged.covariance, full_snap.covariance, places=11)
        self.assertAlmostEqual(merged.correlation, full_snap.correlation, places=11)
        self.assertLess(merged.correlation, -0.95)

        flat = StreamingCovariance()
        for x in xs:
            flat.update(x, 280.0)
        self.assertEqual(flat.snapshot().correlation, 0.0)

    def test_sample_retraction_restores_exact_moments(self) -> None:
        base = [0.23, 0.24, 0.25, 0.26, 0.27]
        outlier = 1.85
        m_clean = StreamingMoment()
        m_clean.update_many(base)

        m_retract = StreamingMoment()
        m_retract.update_many(base + [outlier])
        m_retract.retract(outlier)

        self.assertEqual(m_retract.count, m_clean.count)
        self.assertAlmostEqual(m_retract.mean, m_clean.mean, places=11)
        self.assertAlmostEqual(m_retract.variance, m_clean.variance, places=10)

    def test_non_finite_and_retract_underflow_raise_value_error(self) -> None:
        m = StreamingMoment()
        with self.assertRaises(ValueError):
            m.update(float("nan"))
        with self.assertRaises(ValueError):
            m.update(float("inf"))
        with self.assertRaises(ValueError):
            m.retract(1.0)

    def test_lot_moment_tracker_merge_and_mismatch_guard(self) -> None:
        t1 = LotMomentTracker("LOT-A")
        t2 = LotMomentTracker("LOT-A")
        t_other = LotMomentTracker("LOT-B")
        t1.update(0.24, 3.30, 283.0)
        t1.update(0.25, 3.29, 282.0)
        t2.update(0.26, 3.28, 281.0)
        merged = t1.merge(t2)
        self.assertEqual(merged.count, 3)
        self.assertAlmostEqual(merged.profile().ir.mean, 0.25, places=12)
        with self.assertRaises(ValueError):
            t1.merge(t_other)


if __name__ == "__main__":
    unittest.main()
