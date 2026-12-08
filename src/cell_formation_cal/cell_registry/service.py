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
                CREATE TABLE IF NOT EXISTS round_meta (
                    lot_id TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    finalize_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (lot_id, round_id)
                );
                CREATE TABLE IF NOT EXISTS round_ledger (
                    ingest_key TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    is_current INTEGER NOT NULL DEFAULT 1,
                    quality_status TEXT NOT NULL,
                    canonical_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_round_ledger_scope
                    ON round_ledger(lot_id, round_id, cell_id, is_current);
                CREATE INDEX IF NOT EXISTS idx_round_ledger_round
                    ON round_ledger(lot_id, round_id, is_current);
                CREATE TABLE IF NOT EXISTS round_grade_revisions (
                    revision_key TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    baseline_version INTEGER NOT NULL,
                    grade TEXT NOT NULL,
                    release_state TEXT NOT NULL,
                    is_effective INTEGER NOT NULL DEFAULT 1,
                    supersedes_key TEXT,
                    revoke_reason TEXT,
                    confidence REAL NOT NULL,
                    top_probability REAL NOT NULL,
                    drift_level TEXT NOT NULL,
                    is_ood INTEGER NOT NULL,
                    tail_preserved INTEGER NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    evidence_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_round_grades_cell
                    ON round_grade_revisions(lot_id, cell_id, is_effective);
                CREATE INDEX IF NOT EXISTS idx_round_grades_round
                    ON round_grade_revisions(lot_id, round_id, is_effective);
                CREATE TABLE IF NOT EXISTS round_calibration_counts (
                    lot_id TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    valid_count INTEGER NOT NULL,
                    record_count INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (lot_id, round_id)
                );
                CREATE TABLE IF NOT EXISTS telemetry_processed (
                    dedup_key TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    retracted INTEGER NOT NULL DEFAULT 0,
                    canonical_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_telemetry_processed_lot
                    ON telemetry_processed(lot_id);
                """
            )
            for column, declaration in (
                ("round_id", "TEXT"),
                ("round_revision", "INTEGER NOT NULL DEFAULT 1"),
                ("grade_state", "TEXT NOT NULL DEFAULT 'ACTIVE'"),
            ):
                try:
                    cur.execute(f"ALTER TABLE decisions ADD COLUMN {column} {declaration}")
                except sqlite3.OperationalError:
                    # Column already present on an existing database.
                    pass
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
                row_keys = set(r.keys())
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
                        "round_id": str(r["round_id"]) if "round_id" in row_keys and r["round_id"] is not None else None,
                        "round_revision": int(r["round_revision"]) if "round_revision" in row_keys and r["round_revision"] is not None else 1,
                        "grade_state": str(r["grade_state"]) if "grade_state" in row_keys and r["grade_state"] is not None else "ACTIVE",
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

    # ------------------------------------------------------------------
    # Round-scoped supplement ledger and grade revisions
    # ------------------------------------------------------------------

    def round_ledger_existing_keys(self, keys: list[str]) -> set[str]:
        """Return the subset of delivery idempotency keys already persisted."""
        if not keys:
            return set()
        with self._lock:
            placeholders = ",".join("?" for _ in keys)
            rows = self._conn.execute(
                f"SELECT ingest_key FROM round_ledger WHERE ingest_key IN ({placeholders})",
                list(keys),
            ).fetchall()
            return {str(r["ingest_key"]) for r in rows}

    def round_ledger_max_revision(self, lot_id: str, round_id: str, cell_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS rev FROM round_ledger "
                "WHERE lot_id = ? AND round_id = ? AND cell_id = ?",
                (lot_id, round_id, cell_id),
            ).fetchone()
            return int(row["rev"])

    def round_insert_ledger_batch(
        self,
        rows: list[dict[str, Any]],
        supersede_cells: list[tuple[str, str, str]],
    ) -> None:
        """Atomically supersede prior current readings and insert new ledger rows."""
        if not rows:
            return
        with self._lock:
            cur = self._conn.cursor()
            for lot_id, round_id, cell_id in supersede_cells:
                cur.execute(
                    "UPDATE round_ledger SET is_current = 0 "
                    "WHERE lot_id = ? AND round_id = ? AND cell_id = ? AND is_current = 1",
                    (lot_id, round_id, cell_id),
                )
            cur.executemany(
                """
                INSERT INTO round_ledger(
                    ingest_key, lot_id, round_id, cell_id, sequence_no, content_hash,
                    revision, is_current, quality_status, canonical_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["ingest_key"]),
                        str(r["lot_id"]),
                        str(r["round_id"]),
                        str(r["cell_id"]),
                        int(r["sequence_no"]),
                        str(r["content_hash"]),
                        int(r["revision"]),
                        int(r.get("is_current", 1)),
                        str(r["quality_status"]),
                        str(r["canonical_json"]),
                        float(r["created_at"]),
                    )
                    for r in rows
                ],
            )
            self._conn.commit()

    def round_list_current_ledger(self) -> list[dict[str, Any]]:
        """Return every current authoritative ledger row in insertion order (for restart recovery)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM round_ledger WHERE is_current = 1 ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def round_get_meta(self, lot_id: str, round_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM round_meta WHERE lot_id = ? AND round_id = ?",
                (lot_id, round_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def round_list_meta(self, lot_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if lot_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM round_meta ORDER BY lot_id ASC, updated_at ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM round_meta WHERE lot_id = ? ORDER BY updated_at ASC",
                    (lot_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def round_upsert_meta(
        self,
        lot_id: str,
        round_id: str,
        status: str,
        now: float,
        increment_finalize: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO round_meta(lot_id, round_id, status, finalize_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(lot_id, round_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    finalize_count = round_meta.finalize_count + CASE WHEN ? THEN 1 ELSE 0 END
                """,
                (lot_id, round_id, status, 1 if increment_finalize else 0, now, now, 1 if increment_finalize else 0),
            )
            self._conn.commit()
            return self.round_get_meta(lot_id, round_id) or {}

    def round_set_finalized(self, lot_id: str, round_id: str, now: float) -> int:
        """Mark the round finalized and release all current effective grade revisions."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO round_meta(lot_id, round_id, status, finalize_count, created_at, updated_at)
                VALUES (?, ?, 'FINALIZED', 1, ?, ?)
                ON CONFLICT(lot_id, round_id) DO UPDATE SET
                    status = 'FINALIZED',
                    updated_at = excluded.updated_at,
                    finalize_count = round_meta.finalize_count + 1
                """,
                (lot_id, round_id, now, now),
            )
            cur.execute(
                "UPDATE round_grade_revisions SET release_state = 'RELEASED' "
                "WHERE lot_id = ? AND round_id = ? AND is_effective = 1",
                (lot_id, round_id),
            )
            updated = cur.rowcount
            cur.execute(
                """
                INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                VALUES ('ROUND_FINALIZED', ?, ?, ?, ?)
                """,
                (
                    lot_id,
                    self.get_active_baseline().version,
                    json.dumps({"round_id": round_id, "released_revisions": int(updated or 0)}),
                    now,
                ),
            )
            self._conn.commit()
            return int(updated or 0)

    def round_upsert_calibration_count(
        self,
        lot_id: str,
        round_id: str,
        valid_count: int,
        record_count: int,
        now: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO round_calibration_counts(lot_id, round_id, valid_count, record_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(lot_id, round_id) DO UPDATE SET
                    valid_count = excluded.valid_count,
                    record_count = excluded.record_count,
                    updated_at = excluded.updated_at
                """,
                (lot_id, round_id, int(valid_count), int(record_count), now),
            )
            self._conn.commit()

    def round_list_calibration_counts(self, lot_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if lot_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM round_calibration_counts ORDER BY lot_id ASC, round_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM round_calibration_counts WHERE lot_id = ? ORDER BY round_id ASC",
                    (lot_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def round_get_grade_row(
        self,
        lot_id: str,
        cell_id: str,
        round_id: str | None = None,
        baseline_version: int | None = None,
        effective_only: bool = True,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM round_grade_revisions WHERE lot_id = ? AND cell_id = ?"
        params: list[Any] = [lot_id, cell_id]
        if round_id is not None:
            sql += " AND round_id = ?"
            params.append(round_id)
        if baseline_version is not None:
            sql += " AND baseline_version = ?"
            params.append(baseline_version)
        if effective_only:
            sql += " AND is_effective = 1"
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def round_get_effective_rows(
        self,
        lot_id: str,
        round_id: str,
        baseline_version: int | None = None,
    ) -> list[dict[str, Any]]:
        """Load all current effective grade revisions for one round in a single query."""
        sql = (
            "SELECT * FROM round_grade_revisions "
            "WHERE lot_id = ? AND round_id = ? AND is_effective = 1"
        )
        params: list[Any] = [lot_id, round_id]
        if baseline_version is not None:
            sql += " AND baseline_version = ?"
            params.append(baseline_version)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def round_round_exists(self, lot_id: str, round_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM round_ledger WHERE lot_id = ? AND round_id = ? LIMIT 1",
                (lot_id, round_id),
            ).fetchone()
            return row is not None

    def round_list_grade_rows(
        self,
        lot_id: str,
        round_id: str | None = None,
        include_revoked: bool = True,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM round_grade_revisions WHERE lot_id = ?"
        params: list[Any] = [lot_id]
        if round_id is not None:
            sql += " AND round_id = ?"
            params.append(round_id)
        if not include_revoked:
            sql += " AND is_effective = 1"
        sql += " ORDER BY round_id ASC, sequence_no ASC, cell_id ASC, created_at ASC, rowid ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def round_revoke_for_baseline(
        self,
        target_version: int,
        reason: ArbiterReason = ArbiterReason.INVALIDATED_BY_ROLLBACK,
    ) -> int:
        """Revoke effective round revisions bound to a baseline other than target."""
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT revision_key, reason_codes_json FROM round_grade_revisions "
                "WHERE is_effective = 1 AND baseline_version != ?",
                (target_version,),
            ).fetchall()
            for row in rows:
                reasons = json.loads(str(row["reason_codes_json"]))
                if reason.value not in reasons:
                    reasons.append(reason.value)
                cur.execute(
                    "UPDATE round_grade_revisions SET is_effective = 0, release_state = 'REVOKED', "
                    "revoke_reason = ?, reason_codes_json = ? WHERE revision_key = ?",
                    (reason.value, json.dumps(reasons), str(row["revision_key"])),
                )
            self._conn.commit()
            return len(rows)

    def commit_round_settlement(
        self,
        *,
        lot_id: str,
        round_id: str,
        meta_status: str,
        now: float,
        grade_rows: list[dict[str, Any]],
        update_grade_rows: list[dict[str, Any]],
        new_mirror_decisions: list[GradingDecision],
        update_mirror_decisions: list[GradingDecision],
        revoked_mirror_keys: list[tuple[str, ArbiterReason]],
        audit_events: list[dict[str, Any]],
        increment_finalize: bool = False,
        release_all_effective: bool = False,
    ) -> None:
        """Commit a round settlement atomically across round revisions and the decision ledger."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO round_meta(lot_id, round_id, status, finalize_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(lot_id, round_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    finalize_count = round_meta.finalize_count + CASE WHEN ? THEN 1 ELSE 0 END
                """,
                (
                    lot_id,
                    round_id,
                    meta_status,
                    1 if increment_finalize else 0,
                    now,
                    now,
                    1 if increment_finalize else 0,
                ),
            )

            for revision in update_grade_rows:
                cur.execute(
                    """
                    UPDATE round_grade_revisions SET confidence = ?, top_probability = ?,
                        drift_level = ?, is_ood = ?, tail_preserved = ?, reason_codes_json = ?
                    WHERE revision_key = ?
                    """,
                    (
                        float(revision["confidence"]),
                        float(revision["top_probability"]),
                        str(revision["drift_level"]),
                        1 if revision.get("is_ood") else 0,
                        1 if revision.get("tail_preserved") else 0,
                        json.dumps(list(revision.get("reason_codes", []))),
                        str(revision["revision_key"]),
                    ),
                )

            for revision in grade_rows:
                prior_key = revision.get("supersedes_key")
                cur.execute(
                    "UPDATE round_grade_revisions SET is_effective = 0 "
                    "WHERE lot_id = ? AND round_id = ? AND cell_id = ? AND baseline_version = ? "
                    "AND is_effective = 1",
                    (
                        lot_id,
                        round_id,
                        str(revision["cell_id"]),
                        int(revision["baseline_version"]),
                    ),
                )
                if prior_key and revision.get("revoke_prior_reason"):
                    prior_rev_row = cur.execute(
                        "SELECT reason_codes_json FROM round_grade_revisions WHERE revision_key = ?",
                        (str(prior_key),),
                    ).fetchone()
                    prior_reasons = (
                        json.loads(str(prior_rev_row["reason_codes_json"]))
                        if prior_rev_row is not None
                        else []
                    )
                    revoke_code = str(revision["revoke_prior_reason"])
                    if revoke_code not in prior_reasons:
                        prior_reasons.append(revoke_code)
                    cur.execute(
                        "UPDATE round_grade_revisions SET release_state = 'REVOKED', revoke_reason = ?, "
                        "reason_codes_json = ? WHERE revision_key = ?",
                        (revoke_code, json.dumps(prior_reasons), str(prior_key)),
                    )
                cur.execute(
                    """
                    INSERT INTO round_grade_revisions(
                        revision_key, lot_id, round_id, cell_id, sequence_no, revision,
                        baseline_version, grade, release_state, is_effective, supersedes_key,
                        revoke_reason, confidence, top_probability, drift_level, is_ood,
                        tail_preserved, reason_codes_json, evidence_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(revision["revision_key"]),
                        lot_id,
                        round_id,
                        str(revision["cell_id"]),
                        int(revision["sequence_no"]),
                        int(revision.get("revision", 1)),
                        int(revision["baseline_version"]),
                        str(revision["grade"]),
                        str(revision.get("release_state", "EARLY")),
                        prior_key,
                        revision.get("revoke_reason"),
                        float(revision["confidence"]),
                        float(revision["top_probability"]),
                        str(revision["drift_level"]),
                        1 if revision.get("is_ood") else 0,
                        1 if revision.get("tail_preserved") else 0,
                        json.dumps(list(revision.get("reason_codes", []))),
                        str(revision["evidence_hash"]),
                        now,
                    ),
                )

            if release_all_effective:
                cur.execute(
                    "UPDATE round_grade_revisions SET release_state = 'RELEASED' "
                    "WHERE lot_id = ? AND round_id = ? AND is_effective = 1",
                    (lot_id, round_id),
                )

            for key, reason in revoked_mirror_keys:
                row = cur.execute(
                    "SELECT reason_codes_json FROM decisions WHERE decision_key = ?", (key,)
                ).fetchone()
                reasons = json.loads(str(row["reason_codes_json"])) if row else []
                if reason.value not in reasons:
                    reasons.append(reason.value)
                cur.execute(
                    "UPDATE decisions SET invalidated = 1, reason_codes_json = ? WHERE decision_key = ?",
                    (json.dumps(reasons), key),
                )

            for decision in update_mirror_decisions:
                cur.execute(
                    """
                    UPDATE decisions SET grade = ?, confidence = ?, top_probability = ?, drift_level = ?,
                        is_ood = ?, tail_preserved = ?, reason_codes_json = ?, invalidated = 0,
                        grade_state = 'EFFECTIVE'
                    WHERE decision_key = ?
                    """,
                    (
                        decision.grade.value,
                        decision.confidence,
                        decision.top_probability,
                        decision.drift_level,
                        1 if decision.is_ood else 0,
                        1 if decision.tail_preserved else 0,
                        json.dumps([r.value for r in decision.reason_codes]),
                        decision.decision_key,
                    ),
                )

            for decision in new_mirror_decisions:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO decisions(
                        decision_key, lot_id, cell_id, line_id, sequence_no, baseline_version,
                        grade, confidence, top_probability, drift_level, is_ood,
                        tail_preserved, invalidated, reason_codes_json, created_at,
                        round_id, round_revision, grade_state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        now,
                        round_id,
                        int(getattr(decision, "round_revision", 1) or 1),
                        "EFFECTIVE",
                    ),
                )

            for event in audit_events:
                cur.execute(
                    """
                    INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(event["event_type"]),
                        str(event.get("lot_id", lot_id)),
                        int(event.get("baseline_version", 0)),
                        json.dumps(event.get("detail", {}), sort_keys=True),
                        float(event.get("created_at", now)),
                    ),
                )
            self._conn.commit()

    def mark_round_cell_revoked(
        self,
        lot_id: str,
        round_id: str,
        cell_id: str,
        reason: ArbiterReason,
        now: float,
    ) -> dict[str, Any] | None:
        """Explicitly revoke the current effective grade of one cell in a round."""
        with self._lock:
            row = self.round_get_grade_row(lot_id, cell_id, round_id=round_id)
            if row is None:
                return None
            cur = self._conn.cursor()
            reasons = json.loads(str(row["reason_codes_json"]))
            if reason.value not in reasons:
                reasons.append(reason.value)
            cur.execute(
                "UPDATE round_grade_revisions SET is_effective = 0, release_state = 'REVOKED', "
                "revoke_reason = ?, reason_codes_json = ? WHERE revision_key = ?",
                (reason.value, json.dumps(reasons), str(row["revision_key"])),
            )
            cur.execute(
                "UPDATE decisions SET invalidated = 1, reason_codes_json = ? "
                "WHERE decision_key = ?",
                (json.dumps(reasons), str(row["revision_key"])),
            )
            cur.execute(
                """
                INSERT INTO audit_events(event_type, lot_id, baseline_version, detail_json, created_at)
                VALUES ('ROUND_GRADE_REVOKED', ?, ?, ?, ?)
                """,
                (
                    lot_id,
                    int(row["baseline_version"]),
                    json.dumps({"round_id": round_id, "cell_id": cell_id, "reason": reason.value,
                                "old_grade": row["grade"]}),
                    now,
                ),
            )
            self._conn.commit()
            return row

    # ------------------------------------------------------------------
    # Durable legacy telemetry processing ledger (restart idempotency)
    # ------------------------------------------------------------------

    def filter_new_processed_telemetry(self, entries: list[dict[str, Any]]) -> list[str]:
        """Insert unseen processed-record keys and return the keys that were newly recorded."""
        if not entries:
            return []
        keys = [str(e["dedup_key"]) for e in entries]
        with self._lock:
            placeholders = ",".join("?" for _ in keys)
            existing = {
                str(r["dedup_key"])
                for r in self._conn.execute(
                    f"SELECT dedup_key FROM telemetry_processed WHERE dedup_key IN ({placeholders})",
                    keys,
                ).fetchall()
            }
            new_entries = [e for e in entries if str(e["dedup_key"]) not in existing]
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO telemetry_processed(
                    dedup_key, lot_id, cell_id, sequence_no, content_hash, retracted,
                    canonical_json, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                [
                    (
                        str(e["dedup_key"]),
                        str(e["lot_id"]),
                        str(e["cell_id"]),
                        int(e["sequence_no"]),
                        str(e["content_hash"]),
                        str(e["canonical_json"]),
                        float(e["created_at"]),
                    )
                    for e in new_entries
                ],
            )
            self._conn.commit()
            return [str(e["dedup_key"]) for e in new_entries]

    def mark_processed_telemetry_retracted(self, lot_id: str, cell_id: str, sequence_no: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE telemetry_processed SET retracted = 1 "
                "WHERE lot_id = ? AND cell_id = ? AND sequence_no = ?",
                (lot_id, cell_id, int(sequence_no)),
            )
            self._conn.commit()

    def list_processed_telemetry(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM telemetry_processed ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
            return [dict(r) for r in rows]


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
