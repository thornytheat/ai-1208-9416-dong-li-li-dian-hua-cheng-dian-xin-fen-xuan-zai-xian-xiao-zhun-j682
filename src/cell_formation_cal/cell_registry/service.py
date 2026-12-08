"""SQLite WAL registry for versioned baselines, idempotent decisions, bench, and fuzz checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sqlite3
import tempfile
import threading
import time
import tracemalloc
from typing import Any

from ..binning_arbiter.contracts import ArbiterReason, CellGrade, GradingDecision, GradingPolicy
from ..binning_arbiter.service import BinningArbiterService
from ..cell_ingest.contracts import BufferPolicy
from ..cell_ingest.service import CellTelemetryIngestor
from ..cohort_shrink.service import CohortShrinkageEngine
from ..grade_calibrator.contracts import CalibrationParams
from ..grade_calibrator.service import GradeCalibratorService, stable_sigmoid, stable_softmax
from ..lot_drift.contracts import DriftConfig, LotDriftAssessment
from ..lot_drift.service import LotDriftDetector
from ..scale_bridge.service import ScaleBridgeService, standardize_affine_series
from ..welford_moments.service import LotMomentTracker, StreamingMoment
from .contracts import (
    BaselineRecord,
    BaselineVersionConflictError,
    BenchMetrics,
    FuzzReport,
    RegistryErrorCode,
    RollbackResult,
)


def default_baseline_payload() -> dict[str, object]:
    """Return canonical v1 calibration baseline and grading threshold payload."""
    return {
        "ref_means": [0.245, 3.295, 282.5],
        "ref_stds": [0.018, 0.012, 2.4],
        "prior_strength": 16.0,
        "selection_bias_gamma": 0.25,
        "temperature": 1.15,
        "ood_z_threshold": 4.2,
        "a_plus_min_prob": 0.55,
        "a_min_prob": 0.65,
        "b_min_prob": 0.50,
        "tail_guard_min_prob": 0.72,
        "tail_guard_min_margin": 0.30,
        "drift_watch": 0.12,
        "drift_warning": 0.24,
        "drift_critical": 0.40,
    }


class CellRegistryStore:
    """Thread-safe SQLite WAL persistence store for baselines, grading ledgers, and drift state."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            mode_row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS baselines (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    notes TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS decisions (
                    decision_key TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    line_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    grade TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    top_probability REAL NOT NULL,
                    drift_level TEXT NOT NULL,
                    is_ood INTEGER NOT NULL,
                    tail_preserved INTEGER NOT NULL,
                    invalidated INTEGER NOT NULL DEFAULT 0,
                    reason_codes_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_decisions_lot ON decisions(lot_id, invalidated);
                CREATE TABLE IF NOT EXISTS drift_snapshots (
                    lot_id TEXT PRIMARY KEY,
                    baseline_version INTEGER NOT NULL,
                    alert_level TEXT NOT NULL,
                    composite_score REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    lot_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            existing = cur.execute("SELECT COUNT(*) AS cnt FROM baselines").fetchone()
            if existing["cnt"] == 0:
                cur.execute(
                    """
                    INSERT INTO baselines(version, name, payload_json, is_active, created_at, notes)
                    VALUES (?, ?, ?, 1, ?, ?)
                    """,
                    (
                        1,
                        "lfp-280ah-formation-v1",
                        json.dumps(default_baseline_payload(), sort_keys=True),
                        time.time(),
                        "initial plant baseline",
                    ),
                )
            self._conn.commit()
            return str(mode_row[0]).lower() if mode_row else "wal"

    def _row_to_baseline(self, row: sqlite3.Row) -> BaselineRecord:
        return BaselineRecord(
            version=int(row["version"]),
            name=str(row["name"]),
            is_active=bool(row["is_active"]),
            created_at=float(row["created_at"]),
            notes=str(row["notes"]),
            payload=json.loads(str(row["payload_json"])),
        )

    def get_active_baseline(self) -> BaselineRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM baselines WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError(f"{RegistryErrorCode.BASELINE_NOT_FOUND.value}: no active baseline")
            return self._row_to_baseline(row)

    def get_baseline(self, version: int) -> BaselineRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM baselines WHERE version = ?", (version,)).fetchone()
            return self._row_to_baseline(row) if row is not None else None

    def list_baselines(self) -> list[BaselineRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM baselines ORDER BY version ASC").fetchall()
            return [self._row_to_baseline(r) for r in rows]

    def publish_baseline(
        self,
        name: str,
        payload: dict[str, object],
        expected_version: int,
        notes: str = "",
    ) -> BaselineRecord:
        """Publish a new monotonic baseline version guarded by optimistic locking."""
        merged_payload = dict(default_baseline_payload())
        merged_payload.update(payload)
        with self._lock:
            active = self.get_active_baseline()
            if active.version != expected_version:
                raise BaselineVersionConflictError(expected_version=expected_version, actual_version=active.version)

            max_row = self._conn.execute("SELECT MAX(version) AS mv FROM baselines").fetchone()
            next_version = int(max_row["mv"] or 0) + 1
            now = time.time()
            cur = self._conn.cursor()
            cur.execute("UPDATE baselines SET is_active = 0 WHERE is_active = 1")
            cur.execute(
                """
                INSERT INTO baselines(version, name, payload_json, is_active, created_at, notes)
                VALUES (?, ?, ?, 1, ?, ?)
                """,
                (next_version, name, json.dumps(merged_payload, sort_keys=True), now, notes),
            )
            cur.execute(
                """
                INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                VALUES ('BASELINE_PUBLISHED', '*', ?, ?, ?)
                """,
                (next_version, json.dumps({"from_version": active.version, "name": name}), now),
            )
            self._conn.commit()
            return BaselineRecord(
                version=next_version,
                name=name,
                is_active=True,
                created_at=now,
                notes=notes,
                payload=merged_payload,
            )

    def rollback_baseline(self, target_version: int) -> RollbackResult:
        """Roll back active baseline to target_version and invalidate stale decisions and drift."""
        with self._lock:
            target = self.get_baseline(target_version)
            if target is None:
                raise KeyError(f"{RegistryErrorCode.BASELINE_NOT_FOUND.value}: version={target_version}")
            active = self.get_active_baseline()
            now = time.time()
            cur = self._conn.cursor()
            cur.execute("UPDATE baselines SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE baselines SET is_active = 1 WHERE version = ?", (target_version,))

            stale_rows = cur.execute(
                "SELECT decision_key, reason_codes_json FROM decisions WHERE invalidated = 0 AND baseline_version != ?",
                (target_version,),
            ).fetchall()
            for row in stale_rows:
                reasons = json.loads(str(row["reason_codes_json"]))
                if ArbiterReason.INVALIDATED_BY_ROLLBACK.value not in reasons:
                    reasons.append(ArbiterReason.INVALIDATED_BY_ROLLBACK.value)
                cur.execute(
                    "UPDATE decisions SET invalidated = 1, reason_codes_json = ? WHERE decision_key = ?",
                    (json.dumps(reasons), str(row["decision_key"])),
                )

            cleared_drift = cur.execute(
                "DELETE FROM drift_snapshots WHERE baseline_version != ?",
                (target_version,),
            ).rowcount

            cur.execute(
                """
                INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                VALUES ('BASELINE_ROLLBACK', '*', ?, ?, ?)
                """,
                (
                    target_version,
                    json.dumps(
                        {
                            "previous_version": active.version,
                            "invalidated_decisions": len(stale_rows),
                            "cleared_drift_lots": cleared_drift,
                        }
                    ),
                    now,
                ),
            )
            self._conn.commit()
            return RollbackResult(
                previous_version=active.version,
                active_version=target_version,
                invalidated_decisions=len(stale_rows),
                cleared_drift_lots=int(cleared_drift or 0),
            )

    def record_decision(self, decision: GradingDecision) -> bool:
        """Persist a grading decision idempotently; returns True if inserted, False if already present."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR IGNORE INTO decisions(
                    decision_key, lot_id, cell_id, line_id, sequence_no, baseline_version,
                    grade, confidence, top_probability, drift_level, is_ood,
                    tail_preserved, invalidated, reason_codes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_key,
                    decision.lot_id,
                    decision.cell_id,
                    decision.line_id,
                    decision.sequence_no,
                    decision.baseline_version,
                    decision.grade.value,
                    decision.confidence,
                    decision.top_probability,
                    decision.drift_level,
                    1 if decision.is_ood else 0,
                    1 if decision.tail_preserved else 0,
                    1 if decision.invalidated else 0,
                    json.dumps([r.value for r in decision.reason_codes]),
                    time.time(),
                ),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def invalidate_lot_decisions(
        self,
        lot_id: str,
        reason: ArbiterReason = ArbiterReason.INVALIDATED_BY_RETRACTION,
    ) -> int:
        """Mark all active persisted decisions for a lot as invalidated."""
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT decision_key, reason_codes_json FROM decisions WHERE lot_id = ? AND invalidated = 0",
                (lot_id,),
            ).fetchall()
            for row in rows:
                reasons = json.loads(str(row["reason_codes_json"]))
                if reason.value not in reasons:
                    reasons.append(reason.value)
                cur.execute(
                    "UPDATE decisions SET invalidated = 1, reason_codes_json = ? WHERE decision_key = ?",
                    (json.dumps(reasons), str(row["decision_key"])),
                )
            cur.execute(
                """
                INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                VALUES ('LOT_INVALIDATED', ?, ?, ?, ?)
                """,
                (lot_id, self.get_active_baseline().version, json.dumps({"reason": reason.value, "count": len(rows)}), time.time()),
            )
            self._conn.commit()
            return len(rows)

    def list_lot_decisions(self, lot_id: str, include_invalidated: bool = False) -> list[dict[str, object]]:
        """Query persisted grading decisions for a lot."""
        with self._lock:
            if include_invalidated:
                rows = self._conn.execute(
                    "SELECT * FROM decisions WHERE lot_id = ? ORDER BY sequence_no ASC, cell_id ASC",
                    (lot_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM decisions WHERE lot_id = ? AND invalidated = 0 ORDER BY sequence_no ASC, cell_id ASC",
                    (lot_id,),
                ).fetchall()
            result: list[dict[str, object]] = []
            for r in rows:
                result.append(
                    {
                        "decision_key": str(r["decision_key"]),
                        "cell_id": str(r["cell_id"]),
                        "lot_id": str(r["lot_id"]),
                        "line_id": str(r["line_id"]),
                        "sequence_no": int(r["sequence_no"]),
                        "baseline_version": int(r["baseline_version"]),
                        "grade": str(r["grade"]),
                        "confidence": round(float(r["confidence"]), 6),
                        "top_probability": round(float(r["top_probability"]), 6),
                        "drift_level": str(r["drift_level"]),
                        "is_ood": bool(r["is_ood"]),
                        "tail_preserved": bool(r["tail_preserved"]),
                        "invalidated": bool(r["invalidated"]),
                        "reason_codes": json.loads(str(r["reason_codes_json"])),
                    }
                )
            return result

    def save_drift_assessment(self, assessment: LotDriftAssessment) -> None:
        """Upsert latest lot drift snapshot in SQLite."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drift_snapshots(lot_id, baseline_version, alert_level, composite_score, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(lot_id) DO UPDATE SET
                    baseline_version = excluded.baseline_version,
                    alert_level = excluded.alert_level,
                    composite_score = excluded.composite_score,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    assessment.lot_id,
                    assessment.baseline_version,
                    assessment.alert_level.value,
                    assessment.composite_score,
                    json.dumps(assessment.to_dict(), sort_keys=True),
                    time.time(),
                ),
            )
            self._conn.commit()

    def get_drift_snapshot(self, lot_id: str) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM drift_snapshots WHERE lot_id = ?", (lot_id,)).fetchone()
            return json.loads(str(row["payload_json"])) if row is not None else None


def run_pipeline_benchmark(items: int = 1500, batch_size: int = 50, seed: int = 42) -> BenchMetrics:
    """Measure scaled end-to-end pipeline throughput, P95 batch latency, and peak memory."""
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(prefix="cell_bench_") as tmpdir:
        store = CellRegistryStore(Path(tmpdir) / "bench.db")
        ingestor = CellTelemetryIngestor(BufferPolicy(max_buffered_records=2048, dedup_window_size=4096))
        moments = LotMomentTracker("LOT-BENCH")
        bridge = ScaleBridgeService(baseline_version=1)
        shrink = CohortShrinkageEngine()
        calibrator = GradeCalibratorService(CalibrationParams(baseline_version=1))
        drift = LotDriftDetector(DriftConfig(baseline_version=1))
        arbiter = BinningArbiterService(GradingPolicy(baseline_version=1))

        batch_latencies_ms: list[float] = []
        recorded = 0

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for offset in range(0, items, batch_size):
                count = min(batch_size, items - offset)
                batch: list[dict[str, Any]] = []
                for j in range(count):
                    idx = offset + j
                    batch.append(
                        {
                            "cell_id": f"BENCH-{idx:05d}",
                            "lot_id": "LOT-BENCH",
                            "line_id": "LINE-A" if idx % 2 == 0 else "LINE-B",
                            "event_ts": 1733640000.0 + idx * 0.5,
                            "sequence_no": idx + 1,
                            "ir_value": 0.245 + rng.gauss(0.0, 0.015),
                            "ir_unit": "mOhm",
                            "ocv_value": 3.295 + rng.gauss(0.0, 0.010),
                            "ocv_unit": "V",
                            "cap_value": 282.5 + rng.gauss(0.0, 2.0),
                            "cap_unit": "Ah",
                            "ambient_temp_c": 25.0 + rng.gauss(0.0, 0.8),
                        }
                    )

                tb0 = time.perf_counter()
                summary = ingestor.ingest_batch("LOT-BENCH", batch)
                for rec in summary.records:
                    if rec.is_complete_valid:
                        ir_c, ocv_c, cap_c = bridge.apply_thermal_compensation(rec)
                        moments.update(ir_c, ocv_c, cap_c)
                profile = moments.profile()
                shrunk = shrink.shrink_cohort(profile)
                transforms = bridge.fit_channel_transforms(profile, shrunk.shrunk_means(), shrunk.shrunk_stds())
                for rec in summary.records:
                    if rec.is_complete_valid:
                        feats = bridge.normalize_record(rec, transforms, expected_baseline_version=1)
                        cal = calibrator.calibrate_cell(feats, shrinkage=shrunk, expected_baseline_version=1)
                        drift_res = drift.observe(feats, expected_baseline_version=1)
                        dec = arbiter.decide_cell(rec, cal, drift_res)
                    else:
                        dec = arbiter.decide_quarantined(rec)
                    if store.record_decision(dec):
                        recorded += 1
                batch_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            journal = store.journal_mode
            store.close()

        batch_latencies_ms.sort()
        p95_idx = min(len(batch_latencies_ms) - 1, int(math.ceil(0.95 * len(batch_latencies_ms))) - 1)
        p95_ms = batch_latencies_ms[max(0, p95_idx)] if batch_latencies_ms else 0.0
        throughput = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchMetrics(
            items=items,
            elapsed_ms=elapsed_ms,
            throughput_per_sec=throughput,
            p95_batch_ms=p95_ms,
            peak_memory_bytes=int(peak_bytes),
            journal_mode=journal,
            decisions_recorded=recorded,
        )


def run_invariance_fuzz_suite(seed: int = 42, rounds: int = 20) -> FuzzReport:
    """Run adversarial invariance checks for permutation, affine shift, huge offset, extreme logits, and faults."""
    rng = random.Random(seed)
    perm_max_err = 0.0
    affine_max_err = 0.0
    huge_offset_err = 0.0
    extreme_logit_failures = 0
    dead_sensor_quarantined = 0
    degenerate_lot_failures = 0

    for _ in range(rounds):
        sample_size = rng.randint(15, 60)
        xs = [rng.gauss(0.245, 0.02) for _ in range(sample_size)]

        # 1. Order-permutation and random chunk parallel-merge invariance
        full = StreamingMoment()
        full.update_many(xs)
        shuffled = list(xs)
        rng.shuffle(shuffled)
        cut = rng.randint(1, sample_size - 1)
        left = StreamingMoment()
        right = StreamingMoment()
        left.update_many(shuffled[:cut])
        right.update_many(shuffled[cut:])
        merged = left.merge(right)
        err_mean = abs(full.mean - merged.mean)
        err_var = abs(full.variance - merged.variance)
        perm_max_err = max(perm_max_err, err_mean, err_var)

        # 2. Affine scale + shift invariance
        scale = rng.uniform(0.05, 500.0)
        shift = rng.uniform(-1e5, 1e5)
        z_orig, _ = standardize_affine_series(xs)
        z_shifted, _ = standardize_affine_series([scale * v + shift for v in xs])
        for a, b in zip(z_orig, z_shifted):
            affine_max_err = max(affine_max_err, abs(a - b))

        # 3. Huge constant offset cancellation check
        base_small = [1.0, 2.0, 3.0, 4.0, 5.0]
        m_small = StreamingMoment()
        m_small.update_many(base_small)
        m_huge = StreamingMoment()
        m_huge.update_many([1e11 + v for v in base_small])
        huge_offset_err = max(huge_offset_err, abs(m_small.variance - m_huge.variance))

        # 4. Extreme logits numerical stability
        extreme_logits = {
            "A+": rng.choice([-1e6, -5000.0, 0.0, 5000.0, 1e6]),
            "A": rng.choice([-1e6, -5000.0, 0.0, 5000.0, 1e6]),
            "B": rng.choice([-1e6, -5000.0, 0.0, 5000.0, 1e6]),
            "SCRAP": rng.choice([-1e6, -5000.0, 0.0, 5000.0, 1e6]),
        }
        try:
            probs = stable_softmax(extreme_logits, temperature=rng.uniform(0.2, 3.0))
            sig = stable_sigmoid(rng.choice([-1e6, 1e6]))
            if not (abs(sum(probs.values()) - 1.0) < 1e-9 and all(math.isfinite(p) for p in probs.values()) and math.isfinite(sig)):
                extreme_logit_failures += 1
        except Exception:
            extreme_logit_failures += 1

    # 5. Dead sensor & tri-state missing check
    ingestor = CellTelemetryIngestor()
    faulty_batch = [
        {"cell_id": "DEAD-1", "lot_id": "LOT-F", "event_ts": 10.0, "sequence_no": 1, "ir_value": -9999.0, "ocv_value": 3.3, "cap_value": 280.0},
        {"cell_id": "DEAD-2", "lot_id": "LOT-F", "event_ts": 11.0, "sequence_no": 2, "ir_value": None, "ocv_value": 3.3, "cap_value": 280.0},
        {"cell_id": "DEAD-3", "lot_id": "LOT-F", "event_ts": 12.0, "sequence_no": 3, "ir_value": float("nan"), "ocv_value": 3.3, "cap_value": 280.0},
        {"cell_id": "ZERO-OK", "lot_id": "LOT-F", "event_ts": 13.0, "sequence_no": 4, "ir_value": 0.0, "ocv_value": 0.0, "cap_value": 0.0, "ambient_temp_c": 0.0},
    ]
    summary = ingestor.ingest_batch("LOT-F", faulty_batch)
    dead_sensor_quarantined = summary.quarantined

    # 6. Degenerate constant lot zero-variance drift check
    bridge = ScaleBridgeService(baseline_version=1)
    detector = LotDriftDetector(DriftConfig(baseline_version=1))
    const_recs = ingestor.ingest_batch(
        "LOT-CONST",
        [
            {
                "cell_id": f"C-{i}",
                "lot_id": "LOT-CONST",
                "line_id": "LINE-A",
                "event_ts": 100.0 + i,
                "sequence_no": i + 1,
                "ir_value": 0.245,
                "ocv_value": 3.295,
                "cap_value": 282.5,
                "ambient_temp_c": 25.0,
            }
            for i in range(12)
        ],
    ).records
    feats = bridge.normalize_batch_affine(list(const_recs), expected_baseline_version=1)
    for feat in feats:
        res = detector.observe(feat, expected_baseline_version=1)
        if not math.isfinite(res.composite_score) or not math.isfinite(res.ir.psi):
            degenerate_lot_failures += 1

    checks = {
        "order_permutation_invariant": perm_max_err < 1e-10,
        "affine_shift_invariant": affine_max_err < 1e-9,
        "huge_offset_resilient": huge_offset_err < 1e-9,
        "extreme_logit_safe": extreme_logit_failures == 0,
        "dead_sensor_quarantined": dead_sensor_quarantined == 3 and summary.accepted == 1,
        "degenerate_constant_lot_safe": degenerate_lot_failures == 0,
    }
    return FuzzReport(
        seed=seed,
        rounds=rounds,
        all_passed=all(checks.values()),
        order_permutation_max_err=perm_max_err,
        affine_shift_max_err=affine_max_err,
        huge_offset_variance_err=huge_offset_err,
        extreme_logit_failures=extreme_logit_failures,
        dead_sensor_quarantined=dead_sensor_quarantined,
        degenerate_lot_failures=degenerate_lot_failures,
        checks=checks,
    )
