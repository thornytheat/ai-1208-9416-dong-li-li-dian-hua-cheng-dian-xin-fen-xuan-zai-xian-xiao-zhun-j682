"""Unit tests for cell_registry SQLite WAL persistence, optimistic locking, rollback, bench, and fuzz."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cell_formation_cal.binning_arbiter import ArbiterReason, CellGrade, GradingDecision
from cell_formation_cal.cell_registry import (
    BaselineVersionConflictError,
    CellRegistryStore,
    run_invariance_fuzz_suite,
    run_pipeline_benchmark,
)


class TestCellRegistry(unittest.TestCase):
    def _decision(self, key: str, lot_id: str, cell_id: str, seq: int, ver: int, grade: CellGrade = CellGrade.A) -> GradingDecision:
        return GradingDecision(
            decision_key=key,
            cell_id=cell_id,
            lot_id=lot_id,
            line_id="LINE-A",
            sequence_no=seq,
            baseline_version=ver,
            grade=grade,
            confidence=0.85,
            top_probability=0.82,
            drift_level="NONE",
            is_ood=False,
            tail_preserved=False,
            invalidated=False,
            reason_codes=(ArbiterReason.NOMINAL_PASS,),
        )

    def test_sqlite_wal_mode_and_initial_baseline_bootstrapped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CellRegistryStore(Path(tmpdir) / "reg.db")
            try:
                self.assertEqual(store.journal_mode, "wal")
                active = store.get_active_baseline()
                self.assertEqual(active.version, 1)
                self.assertTrue(active.is_active)
            finally:
                store.close()

    def test_optimistic_lock_publishes_v2_and_rejects_stale_expected_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CellRegistryStore(Path(tmpdir) / "reg.db")
            try:
                v2 = store.publish_baseline("cal-v2", {"temperature": 1.05}, expected_version=1, notes="recal")
                self.assertEqual(v2.version, 2)
                self.assertEqual(store.get_active_baseline().version, 2)

                with self.assertRaises(BaselineVersionConflictError) as ctx:
                    store.publish_baseline("stale-v2", {"temperature": 1.3}, expected_version=1)
                self.assertEqual(ctx.exception.expected_version, 1)
                self.assertEqual(ctx.exception.actual_version, 2)
            finally:
                store.close()

    def test_idempotent_decision_ledger_ignores_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CellRegistryStore(Path(tmpdir) / "reg.db")
            try:
                dec = self._decision("key-001", "LOT-1", "C-1", 1, 1, CellGrade.A_PLUS)
                self.assertTrue(store.record_decision(dec))
                self.assertFalse(store.record_decision(dec))
                rows = store.list_lot_decisions("LOT-1")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["grade"], "A+")
            finally:
                store.close()

    def test_rollback_baseline_invalidates_stale_version_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CellRegistryStore(Path(tmpdir) / "reg.db")
            try:
                store.record_decision(self._decision("k-v1", "LOT-R", "C-1", 1, 1))
                store.publish_baseline("cal-v2", {"temperature": 1.0}, expected_version=1)
                store.record_decision(self._decision("k-v2", "LOT-R", "C-2", 2, 2))

                res = store.rollback_baseline(target_version=1)
                self.assertEqual(res.previous_version, 2)
                self.assertEqual(res.active_version, 1)
                self.assertEqual(res.invalidated_decisions, 1)

                active_rows = store.list_lot_decisions("LOT-R", include_invalidated=False)
                self.assertEqual([r["cell_id"] for r in active_rows], ["C-1"])

                all_rows = store.list_lot_decisions("LOT-R", include_invalidated=True)
                v2_row = [r for r in all_rows if r["cell_id"] == "C-2"][0]
                self.assertTrue(v2_row["invalidated"])
                self.assertIn(ArbiterReason.INVALIDATED_BY_ROLLBACK.value, v2_row["reason_codes"])
            finally:
                store.close()

    def test_invalidate_lot_decisions_marks_active_entries_for_retraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CellRegistryStore(Path(tmpdir) / "reg.db")
            try:
                store.record_decision(self._decision("k-a", "LOT-X", "C-1", 1, 1))
                store.record_decision(self._decision("k-b", "LOT-X", "C-2", 2, 1))
                count = store.invalidate_lot_decisions("LOT-X", ArbiterReason.INVALIDATED_BY_RETRACTION)
                self.assertEqual(count, 2)
                self.assertEqual(len(store.list_lot_decisions("LOT-X", include_invalidated=False)), 0)
            finally:
                store.close()

    def test_pipeline_benchmark_runs_and_reports_positive_metrics(self) -> None:
        metrics = run_pipeline_benchmark(items=120, batch_size=30, seed=11)
        self.assertEqual(metrics.items, 120)
        self.assertEqual(metrics.decisions_recorded, 120)
        self.assertEqual(metrics.journal_mode, "wal")
        self.assertGreater(metrics.throughput_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_bytes, 0)

    def test_invariance_fuzz_suite_passes_all_checks(self) -> None:
        report = run_invariance_fuzz_suite(seed=42, rounds=10)
        self.assertTrue(report.all_passed)
        self.assertTrue(all(report.checks.values()))
        self.assertEqual(report.extreme_logit_failures, 0)
        self.assertEqual(report.degenerate_lot_failures, 0)


if __name__ == "__main__":
    unittest.main()
