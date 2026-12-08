"""Round-scoped supplementary reporting, deterministic settlement, and grade revocation.

A *formation round* (``round_id``) groups the readings of one formation pass for a lot.
The same round may arrive split across many batches or as one whole message: settlement is
a pure function of the round's current authoritative evidence, so the final per-cell
grades and batch yield are identical under every chunking.

Adjacent rounds are tracked with independent moment accumulators and drift windows, so an
early grade for one round is never backed by another round's evidence. A late record whose
normalized evidence changes a cell's current grade opens a new revision and withdraws the
previous effective grade (including its mirrored decision-ledger row). Every delivery is
idempotent by content/delivery key and all calibration state is rebuilt from the durable
ledger on restart, so retries never double-count or miss calibration samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import threading
import time
from typing import Any, Callable

from ..binning_arbiter.contracts import ArbiterReason, GradingDecision, GradingPolicy
from ..binning_arbiter.service import BinningArbiterService
from ..cell_ingest.contracts import BufferPolicy, CanonicalCellRecord
from ..cell_ingest.service import (
    CellTelemetryIngestor,
    canonical_record_fingerprint,
    canonical_record_from_dict,
    canonical_record_to_dict,
)
from ..cohort_shrink.service import CohortShrinkageEngine
from ..grade_calibrator.service import GradeCalibratorService
from ..lot_drift.contracts import DriftConfig
from ..lot_drift.service import LotDriftDetector
from ..scale_bridge.service import ScaleBridgeService
from ..welford_moments.service import LotMomentTracker
from .contracts import (
    GRADE_BINS,
    GradeLifecycle,
    RoundGradeView,
    RoundStatus,
    ReleaseState,
    build_yield,
    empty_grade_counts,
)

ROUND_ID_FIELDS: tuple[str, ...] = (
    "round_id",
    "roundId",
    "round",
    "formation_round_id",
    "formationRoundId",
    "formation_round",
    "formationRound",
    "round_code",
    "roundCode",
    "round_no",
    "roundNo",
    "round_seq",
    "roundSeq",
    "rnd",
)

SUPPLEMENT_MARKER_FIELDS: tuple[str, ...] = (
    "is_supplement",
    "isSupplement",
    "supplement",
    "is_supplementary",
    "is_correction",
    "isCorrection",
    "late_report",
    "is_late",
)
SUPPLEMENT_REPORT_TYPES: frozenset[str] = frozenset(
    {"supplement", "supplementary", "correction", "corrected", "late", "late_report", "re-report", "rereport"}
)
EXPLICIT_KEY_FIELDS: tuple[str, ...] = (
    "idempotency_key",
    "idempotencyKey",
    "report_id",
    "reportId",
    "supplement_id",
    "supplementId",
    "record_id",
    "recordId",
    "delivery_id",
    "deliveryId",
    "message_id",
    "messageId",
    "uuid",
)
FINALIZE_FIELDS: tuple[str, ...] = ("final", "finalize", "is_final", "complete", "completed", "round_complete", "release")


def normalize_round_id(value: Any) -> str | None:
    """Normalize any round identifier carrier to a stable non-empty string."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    text = str(value).strip()
    return text or None


def detect_round_id(raw: dict[str, Any]) -> str | None:
    """Extract a round identifier from one raw telemetry payload."""
    for field in ROUND_ID_FIELDS:
        if field in raw:
            rid = normalize_round_id(raw.get(field))
            if rid is not None:
                return rid
    return None


def detect_supplement(raw: dict[str, Any]) -> bool:
    """Detect explicit supplementary/correction reporting markers."""
    for field in SUPPLEMENT_MARKER_FIELDS:
        value = raw.get(field)
        if isinstance(value, bool):
            if value:
                return True
        elif value is not None and str(value).strip().lower() in ("1", "true", "yes", "y", "on"):
            return True
    report_type = raw.get("report_type") or raw.get("reportType") or raw.get("kind")
    if report_type is not None and str(report_type).strip().lower() in SUPPLEMENT_REPORT_TYPES:
        return True
    return False


def detect_finalize_flag(payload: Any) -> bool:
    """Detect a round-finalization/release flag in an envelope or record."""
    if isinstance(payload, dict):
        for field in FINALIZE_FIELDS:
            value = payload.get(field)
            if isinstance(value, bool):
                if value:
                    return True
            elif value is not None and str(value).strip().lower() in ("1", "true", "yes", "y", "on"):
                return True
    return False


@dataclass
class _RoundState:
    """In-memory authoritative state for one ``(lot_id, round_id)``."""

    lot_id: str
    round_id: str
    records: dict[str, CanonicalCellRecord] = field(default_factory=dict)
    content_hashes: dict[str, str] = field(default_factory=dict)
    moments: LotMomentTracker | None = None
    status: str = RoundStatus.OPEN.value
    created_at: float = 0.0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        if self.moments is None:
            self.moments = LotMomentTracker(self.lot_id)


class RoundSupplementService:
    """Coordinates durable round ledgers, deterministic settlement, revocation, and recovery."""

    def __init__(
        self,
        registry: Any,
        *,
        bridge: ScaleBridgeService,
        shrink: CohortShrinkageEngine,
        calibrator: GradeCalibratorService,
        drift_config_provider: Callable[[], DriftConfig],
        policy_provider: Callable[[], GradingPolicy],
        line_default_units: dict[str, dict[str, str]] | None = None,
        buffer_policy: BufferPolicy | None = None,
    ) -> None:
        self._registry = registry
        self._bridge = bridge
        self._shrink = shrink
        self._calibrator = calibrator
        self._drift_config_provider = drift_config_provider
        self._policy_provider = policy_provider
        self._parser = CellTelemetryIngestor(
            policy=buffer_policy or BufferPolicy(),
            line_default_units=line_default_units or {},
        )
        self._lock = threading.RLock()
        self._states: dict[tuple[str, str], _RoundState] = {}
        self._recover()

    @property
    def tracked_rounds(self) -> int:
        """Number of round states currently held in memory."""
        return len(self._states)

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def _recover(self) -> None:
        """Rebuild in-memory round state and calibration counts from the durable ledger."""
        meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for meta in self._registry.round_list_meta():
            meta_by_key[(str(meta["lot_id"]), str(meta["round_id"]))] = meta

        rows = self._registry.round_list_current_ledger()
        for row in rows:
            lot_id = str(row["lot_id"])
            round_id = str(row["round_id"])
            key = (lot_id, round_id)
            state = self._states.get(key)
            if state is None:
                meta = meta_by_key.get(key)
                now = float(row.get("created_at") or time.time())
                state = _RoundState(
                    lot_id=lot_id,
                    round_id=round_id,
                    status=str(meta["status"]) if meta else RoundStatus.OPEN.value,
                    created_at=float(meta["created_at"]) if meta else now,
                    updated_at=float(meta["updated_at"]) if meta else now,
                )
                self._states[key] = state

            record = canonical_record_from_dict(json.loads(str(row["canonical_json"])))
            state.records[record.cell_id] = record
            state.content_hashes[record.cell_id] = str(row["content_hash"])
            if record.is_complete_valid:
                ir_c, ocv_c, cap_c = self._bridge.apply_thermal_compensation(record)
                assert state.moments is not None
                state.moments.update(ir_c, ocv_c, cap_c)

        now = time.time()
        for (lot_id, round_id), state in self._states.items():
            valid_count = state.moments.count if state.moments is not None else 0
            self._registry.round_upsert_calibration_count(
                lot_id, round_id, valid_count, len(state.records), now
            )

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(
        self,
        lot_id: str,
        round_id: str,
        raw_records: list[dict[str, Any]],
        *,
        finalize: bool = False,
        report_kind: str = "telemetry",
    ) -> dict[str, Any]:
        """Ingest a round report (or supplementary batch) and settle the whole round."""
        if not lot_id or not str(lot_id).strip():
            raise ValueError("lot_id must be non-empty")
        rid = normalize_round_id(round_id) or "R1"
        with self._lock:
            now = time.time()
            active_ver = int(self._registry.get_active_baseline().version)
            state = self._states.get((lot_id, rid))
            if state is None:
                meta = self._registry.round_get_meta(lot_id, rid)
                state = _RoundState(
                    lot_id=lot_id,
                    round_id=rid,
                    status=str(meta["status"]) if meta else RoundStatus.OPEN.value,
                    created_at=float(meta["created_at"]) if meta else now,
                    updated_at=now,
                )
                self._states[(lot_id, rid)] = state

            incoming: list[dict[str, Any]] = []
            submitted_cell_order: list[str] = []
            seen_keys: set[str] = set()
            replayed = 0
            quarantined_incoming = 0
            identity_rejected = 0

            for raw in raw_records:
                if not isinstance(raw, dict):
                    identity_rejected += 1
                    continue
                record = self._parser.parse_record(raw, default_lot_id=lot_id)
                # The submission scope (path/runtime lot) is authoritative; never let a
                # mismatched embedded lot_id split a round's evidence or ledger mirrors.
                if record.lot_id != lot_id:
                    record = replace(record, lot_id=lot_id)
                submitted_cell_order.append(record.cell_id)
                if any(code.value == "INGEST_MISSING_IDENTITY" for code in record.error_codes):
                    identity_rejected += 1
                    quarantined_incoming += 1
                    continue

                fingerprint = canonical_record_fingerprint(record)
                key = self._make_ingest_key(lot_id, rid, record, raw, fingerprint)
                if key in seen_keys:
                    replayed += 1
                    continue
                seen_keys.add(key)
                existing = self._registry.round_ledger_existing_keys([key])
                if key in existing:
                    replayed += 1
                    continue

                if not record.is_complete_valid:
                    quarantined_incoming += 1

                incoming.append(
                    {
                        "record": record,
                        "fingerprint": fingerprint,
                        "ingest_key": key,
                        "raw": raw,
                    }
                )

            # Assign per-cell reading revisions, including multiple occurrences in one batch.
            rev_by_cell: dict[str, int] = {}
            ledger_rows: list[dict[str, Any]] = []
            last_index_by_cell: dict[str, int] = {}
            for idx, item in enumerate(incoming):
                rec: CanonicalCellRecord = item["record"]
                cell = rec.cell_id
                if cell not in rev_by_cell:
                    rev_by_cell[cell] = self._registry.round_ledger_max_revision(lot_id, rid, cell)
                rev_by_cell[cell] += 1
                revision = rev_by_cell[cell]
                last_index_by_cell[cell] = idx
                ledger_rows.append(
                    {
                        "ingest_key": item["ingest_key"],
                        "lot_id": lot_id,
                        "round_id": rid,
                        "cell_id": cell,
                        "sequence_no": rec.sequence_no,
                        "content_hash": item["fingerprint"],
                        "revision": revision,
                        "is_current": 1,
                        "quality_status": rec.status.value,
                        "canonical_json": json.dumps(canonical_record_to_dict(rec), sort_keys=True, ensure_ascii=False),
                        "created_at": now,
                    }
                )
            for idx, row in enumerate(ledger_rows):
                if last_index_by_cell[str(row["cell_id"])] != idx:
                    row["is_current"] = 0

            supersede_cells = sorted({(lot_id, rid, str(row["cell_id"])) for row in ledger_rows})
            if ledger_rows:
                self._registry.round_insert_ledger_batch(ledger_rows, supersede_cells)

            # Apply new authoritative evidence to the incremental round calibration state.
            for item in incoming:
                rec = item["record"]
                cell = rec.cell_id
                old = state.records.get(cell)
                if old is not None and old.is_complete_valid:
                    ir_c, ocv_c, cap_c = self._bridge.apply_thermal_compensation(old)
                    assert state.moments is not None
                    state.moments.retract(ir_c, ocv_c, cap_c)
                if rec.is_complete_valid:
                    ir_c, ocv_c, cap_c = self._bridge.apply_thermal_compensation(rec)
                    assert state.moments is not None
                    state.moments.update(ir_c, ocv_c, cap_c)
                state.records[cell] = rec
                state.content_hashes[cell] = item["fingerprint"]

            # Decide round lifecycle transition for late supplements to finalized rounds.
            was_finalized = state.status == RoundStatus.FINALIZED.value
            has_new_evidence = bool(incoming)
            if finalize:
                meta_status = RoundStatus.FINALIZED.value
            elif was_finalized and has_new_evidence:
                meta_status = RoundStatus.SUPPLEMENTED.value
            else:
                meta_status = state.status if state.status in (s.value for s in RoundStatus) else RoundStatus.OPEN.value
            state.status = meta_status
            state.updated_at = now

            settlement = self._settle_round(
                state=state,
                active_ver=active_ver,
                now=now,
                meta_status=meta_status,
                finalize=finalize,
            )

            valid_count = state.moments.count if state.moments is not None else 0
            self._registry.round_upsert_calibration_count(
                lot_id, rid, valid_count, len(state.records), now
            )

            summary = self.get_round_summary(lot_id, rid)
            view_by_cell = {
                str(g["cell_id"]): g for g in summary.get("grades", [])
            }
            decisions_out: list[dict[str, Any]] = []
            for cell in submitted_cell_order:
                view = view_by_cell.get(cell)
                if view is not None:
                    decisions_out.append(dict(view))
            accepted = sum(1 for item in incoming if item["record"].is_complete_valid)
            result = {
                "lot_id": lot_id,
                "round_id": rid,
                "baseline_version": active_ver,
                "round_status": meta_status,
                "received": len(raw_records),
                "accepted": accepted,
                "quarantined": quarantined_incoming,
                "replayed": replayed,
                "new_revisions": len(incoming),
                "watermark_ts": max(
                    (r.event_ts for r in state.records.values()), default=0.0
                ),
                "decisions": decisions_out,
                "revoked": settlement["revoked"],
                "round": summary,
                "round_summary": summary,
                "yield": summary.get("yield", {}),
                "yield_rate": summary.get("yield_rate", 0.0),
                "grade_counts": summary.get("grade_counts", {}),
                "shrinkage": settlement["shrinkage"],
                "drift": settlement["drift"],
                "report_kind": report_kind,
                "identity_rejected": identity_rejected,
                "ingest": {
                    "accepted": accepted,
                    "late_accepted": 0,
                    "duplicates": replayed,
                    "quarantined": quarantined_incoming,
                    "dropped_too_late": 0,
                    "evicted_overflow": 0,
                    "watermark_ts": max(
                        (r.event_ts for r in state.records.values()), default=0.0
                    ),
                },
            }
            return result

    # ------------------------------------------------------------------
    # Deterministic settlement
    # ------------------------------------------------------------------

    def _settle_round(
        self,
        *,
        state: _RoundState,
        active_ver: int,
        now: float,
        meta_status: str,
        finalize: bool,
    ) -> dict[str, Any]:
        lot_id = state.lot_id
        round_id = state.round_id
        ordered = sorted(
            state.records.values(),
            key=lambda r: (r.event_ts, r.sequence_no, r.cell_id),
        )

        assert state.moments is not None
        profile = state.moments.profile()
        shrink_report = self._shrink.shrink_cohort(profile)
        transforms = self._bridge.fit_channel_transforms(
            profile,
            shrunk_means=shrink_report.shrunk_means(),
            shrunk_stds=shrink_report.shrunk_stds(),
        )

        drift_config = self._drift_config_provider()
        drift_detector = LotDriftDetector(drift_config)
        feature_rows: list[tuple[str, float, float, float]] = []
        features_by_cell: dict[str, Any] = {}
        for rec in ordered:
            if not rec.is_complete_valid:
                continue
            feats = self._bridge.normalize_record(
                rec, transforms, expected_baseline_version=active_ver
            )
            features_by_cell[rec.cell_id] = feats
            feature_rows.append((rec.cell_id, feats.z_ir, feats.z_ocv, feats.z_cap))
        drift_assessment = drift_detector.load_round_window(
            f"{lot_id}\u0000{round_id}", feature_rows
        )

        policy = self._policy_provider()
        arbiter = BinningArbiterService(policy)
        settled: dict[str, GradingDecision] = {}
        for rec in ordered:
            if rec.is_complete_valid:
                cal = self._calibrator.calibrate_cell(
                    features_by_cell[rec.cell_id],
                    shrinkage=shrink_report,
                    expected_baseline_version=active_ver,
                )
                settled[rec.cell_id] = arbiter.decide_cell(rec, cal, drift_assessment)
            else:
                settled[rec.cell_id] = arbiter.decide_quarantined(rec, drift_assessment.alert_level)

        # One bulk read of prior effective revisions instead of one SELECT per cell.
        prior_by_cell: dict[str, dict[str, Any]] = {
            str(r["cell_id"]): r
            for r in self._registry.round_get_effective_rows(lot_id, round_id, active_ver)
        }

        grade_rows: list[dict[str, Any]] = []
        update_grade_rows: list[dict[str, Any]] = []
        new_mirrors: list[GradingDecision] = []
        update_mirrors: list[GradingDecision] = []
        revoked_mirror_keys: list[tuple[str, ArbiterReason]] = []
        audit_events: list[dict[str, Any]] = []
        revoked_views: list[dict[str, Any]] = []

        for rec in ordered:
            cell = rec.cell_id
            dec = settled[cell]
            content_hash = state.content_hashes.get(cell) or canonical_record_fingerprint(rec)
            prior = prior_by_cell.get(cell)
            decision_payload = {
                "confidence": dec.confidence,
                "top_probability": dec.top_probability,
                "drift_level": dec.drift_level,
                "is_ood": dec.is_ood,
                "tail_preserved": dec.tail_preserved,
                "reason_codes": [r.value for r in dec.reason_codes],
            }

            if (
                prior is not None
                and str(prior["evidence_hash"]) == content_hash
                and str(prior["grade"]) == dec.grade.value
            ):
                # Same evidence and same bin: refresh calibration metrics in place.
                key = str(prior["revision_key"])
                update_grade_rows.append({"revision_key": key, **decision_payload})
                update_mirrors.append(replace(dec, decision_key=key))
                continue

            prior_revision = int(prior["revision"]) if prior is not None else 0
            new_revision = prior_revision + 1
            revision_key = "rg-" + hashlib.sha256(
                "|".join(
                    [lot_id, round_id, cell, str(active_ver), str(new_revision), content_hash]
                ).encode("utf-8")
            ).hexdigest()[:24]

            revoke_reason: ArbiterReason | None = None
            if prior is not None:
                if content_hash != str(prior["evidence_hash"]):
                    revoke_reason = ArbiterReason.INVALIDATED_BY_CONFLICTING_SUPPLEMENT
                else:
                    revoke_reason = ArbiterReason.SUPERSEDED_BY_SUPPLEMENT
                revoked_mirror_keys.append((str(prior["revision_key"]), revoke_reason))
                old_grade = str(prior["grade"])
                revoked_views.append(
                    {
                        "lot_id": lot_id,
                        "round_id": round_id,
                        "cell_id": cell,
                        "old_revision_key": str(prior["revision_key"]),
                        "old_grade": old_grade,
                        "new_grade": dec.grade.value,
                        "reason": revoke_reason.value,
                    }
                )
                audit_events.append(
                    {
                        "event_type": "ROUND_GRADE_REVOKED",
                        "lot_id": lot_id,
                        "baseline_version": active_ver,
                        "created_at": now,
                        "detail": {
                            "round_id": round_id,
                            "cell_id": cell,
                            "old_grade": old_grade,
                            "new_grade": dec.grade.value,
                            "reason": revoke_reason.value,
                            "supersedes_key": str(prior["revision_key"]),
                        },
                    }
                )

            release_state = ReleaseState.RELEASED.value if finalize else ReleaseState.EARLY.value
            grade_rows.append(
                {
                    "revision_key": revision_key,
                    "cell_id": cell,
                    "sequence_no": rec.sequence_no,
                    "revision": new_revision,
                    "baseline_version": active_ver,
                    "grade": dec.grade.value,
                    "release_state": release_state,
                    "supersedes_key": str(prior["revision_key"]) if prior is not None else None,
                    "revoke_prior_reason": revoke_reason.value if revoke_reason is not None else None,
                    "revoke_reason": None,
                    "evidence_hash": content_hash,
                    **decision_payload,
                }
            )
            new_mirrors.append(replace(dec, decision_key=revision_key))
            audit_events.append(
                {
                    "event_type": "ROUND_GRADE_ISSUED",
                    "lot_id": lot_id,
                    "baseline_version": active_ver,
                    "created_at": now,
                    "detail": {
                        "round_id": round_id,
                        "cell_id": cell,
                        "grade": dec.grade.value,
                        "revision": new_revision,
                        "release_state": release_state,
                        "reason_codes": [r.value for r in dec.reason_codes],
                    },
                }
            )

        self._registry.commit_round_settlement(
            lot_id=lot_id,
            round_id=round_id,
            meta_status=meta_status,
            now=now,
            grade_rows=grade_rows,
            update_grade_rows=update_grade_rows,
            new_mirror_decisions=new_mirrors,
            update_mirror_decisions=update_mirrors,
            revoked_mirror_keys=revoked_mirror_keys,
            audit_events=audit_events,
            increment_finalize=bool(finalize),
            release_all_effective=bool(finalize),
        )

        return {
            "revoked": revoked_views,
            "shrinkage": shrink_report.to_dict(),
            "drift": drift_assessment.to_dict(),
        }

    # ------------------------------------------------------------------
    # Queries and lifecycle operations
    # ------------------------------------------------------------------

    def finalize_round(self, lot_id: str, round_id: str) -> dict[str, Any]:
        """Mark a round complete and release all current same-round grades."""
        rid = normalize_round_id(round_id) or "R1"
        with self._lock:
            meta = self._registry.round_get_meta(lot_id, rid)
            if meta is None and (lot_id, rid) not in self._states:
                raise KeyError(f"ROUND_NOT_FOUND: {lot_id}/{rid}")
            now = time.time()
            self._registry.round_set_finalized(lot_id, rid, now)
            state = self._states.get((lot_id, rid))
            if state is not None:
                state.status = RoundStatus.FINALIZED.value
                state.updated_at = now
            return self.get_round_summary(lot_id, rid)

    def revoke_cell(
        self,
        lot_id: str,
        cell_id: str,
        round_id: str | None = None,
        reason: ArbiterReason = ArbiterReason.INVALIDATED_BY_CONFLICTING_SUPPLEMENT,
    ) -> dict[str, Any] | None:
        """Explicitly withdraw the current effective grade of a cell."""
        rid = normalize_round_id(round_id) if round_id is not None else None
        with self._lock:
            if rid is None:
                row = self._registry.round_get_grade_row(lot_id, cell_id, baseline_version=None)
                if row is None:
                    return None
                rid = str(row["round_id"])
            row = self._registry.mark_round_cell_revoked(lot_id, rid, cell_id, reason, time.time())
            if row is None:
                return None
            state = self._states.get((lot_id, rid))
            if state is not None and state.status == RoundStatus.FINALIZED.value:
                state.status = RoundStatus.SUPPLEMENTED.value
            return self.get_cell_grade(lot_id, cell_id, round_id=rid)

    def get_cell_grade(
        self,
        lot_id: str,
        cell_id: str,
        round_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the cell's current effective grade (newest active revision)."""
        rid = normalize_round_id(round_id) if round_id is not None else None
        with self._lock:
            active_ver = int(self._registry.get_active_baseline().version)
            row = self._registry.round_get_grade_row(
                lot_id, cell_id, round_id=rid, baseline_version=active_ver
            )
            if row is None:
                row = self._registry.round_get_grade_row(
                    lot_id, cell_id, round_id=rid, baseline_version=None
                )
            if row is None:
                return {
                    "found": False,
                    "lot_id": lot_id,
                    "round_id": rid,
                    "cell_id": cell_id,
                    "grade": None,
                    "effective_grade": None,
                    "current_grade": None,
                    "lifecycle": GradeLifecycle.REVOKED.value,
                    "invalidated": True,
                    "history": [],
                }
            round_id_resolved = str(row["round_id"])
            history_rows = self._registry.round_list_grade_rows(
                lot_id, round_id_resolved, include_revoked=True
            )
            history = [
                self._grade_row_to_view(r).to_dict()
                for r in history_rows
                if str(r["cell_id"]) == cell_id
            ]
            view = self._grade_row_to_view(row)
            payload = view.to_dict()
            payload["found"] = True
            payload["history"] = history
            return payload

    def get_round_summary(self, lot_id: str, round_id: str) -> dict[str, Any]:
        """Build the deterministic current grade/yield summary for one round."""
        rid = normalize_round_id(round_id) or "R1"
        with self._lock:
            meta = self._registry.round_get_meta(lot_id, rid)
            if meta is None and (lot_id, rid) not in self._states:
                if not self._registry.round_round_exists(lot_id, rid):
                    raise KeyError(f"ROUND_NOT_FOUND: {lot_id}/{rid}")

            active_ver = int(self._registry.get_active_baseline().version)
            rows = self._registry.round_list_grade_rows(lot_id, rid, include_revoked=False)
            chosen_by_cell: dict[str, dict[str, Any]] = {}
            active_rows = [r for r in rows if int(r["baseline_version"]) == active_ver]
            source_rows = active_rows if active_rows else rows
            for row in source_rows:
                cell = str(row["cell_id"])
                existing = chosen_by_cell.get(cell)
                if existing is None or float(row["created_at"]) >= float(existing["created_at"]):
                    chosen_by_cell[cell] = row

            counts = empty_grade_counts()
            grade_views: list[dict[str, Any]] = []
            for row in chosen_by_cell.values():
                grade = str(row["grade"])
                counts[grade] = counts.get(grade, 0) + 1
                grade_views.append(self._grade_row_to_view(row).to_dict())
            grade_views.sort(key=lambda g: (int(g["sequence_no"]), str(g["cell_id"])))

            state = self._states.get((lot_id, rid))
            cal_rows = [
                r
                for r in self._registry.round_list_calibration_counts(lot_id)
                if str(r["round_id"]) == rid
            ]
            if cal_rows:
                cal = cal_rows[0]
                valid_count = int(cal["valid_count"])
                record_count = int(cal["record_count"])
                counts_updated_at = float(cal["updated_at"])
            elif state is not None:
                valid_count = state.moments.count if state.moments is not None else 0
                record_count = len(state.records)
                counts_updated_at = state.updated_at
            else:
                valid_count = 0
                record_count = 0
                counts_updated_at = float(meta["updated_at"]) if meta else time.time()

            quarantined = max(0, record_count - valid_count)
            yield_stats = build_yield(counts, total=len(chosen_by_cell))
            now = time.time()
            return {
                "lot_id": lot_id,
                "round_id": rid,
                "status": str(meta["status"]) if meta else RoundStatus.OPEN.value,
                "baseline_version": active_ver,
                "total_cells": len(chosen_by_cell),
                "record_count": record_count,
                "valid_cells": valid_count,
                "quarantined_cells": quarantined,
                "calibration_count": valid_count,
                "grade_counts": counts,
                "active_grade_counts": dict(counts),
                "grade_bins": list(GRADE_BINS),
                "yield": yield_stats,
                "yield_rate": yield_stats["yield_rate"],
                "usable_yield_rate": yield_stats["usable_yield_rate"],
                "decisions": grade_views,
                "grades": grade_views,
                "created_at": float(meta["created_at"]) if meta else counts_updated_at,
                "updated_at": float(meta["updated_at"]) if meta else now,
            }

    def list_rounds(self, lot_id: str) -> list[dict[str, Any]]:
        """List all round summaries for a lot, ordered by first activity."""
        with self._lock:
            metas = self._registry.round_list_meta(lot_id)
            summaries: list[dict[str, Any]] = []
            seen: set[str] = set()
            for meta in metas:
                rid = str(meta["round_id"])
                seen.add(rid)
                try:
                    summaries.append(self.get_round_summary(lot_id, rid))
                except KeyError:
                    continue
            for (lot, rid) in self._states:
                if lot == lot_id and rid not in seen:
                    summaries.append(self.get_round_summary(lot_id, rid))
            summaries.sort(key=lambda s: (float(s.get("created_at", 0.0)), str(s["round_id"])))
            return summaries

    def get_calibration_counts(self, lot_id: str | None = None, round_id: str | None = None) -> dict[str, Any]:
        """Return persisted per-round calibration sample counts (exactly-once accounting)."""
        with self._lock:
            rows = self._registry.round_list_calibration_counts(lot_id)
            if round_id is not None:
                rid = normalize_round_id(round_id) or round_id
                rows = [r for r in rows if str(r["round_id"]) == rid]
            rounds = [
                {
                    "lot_id": str(r["lot_id"]),
                    "round_id": str(r["round_id"]),
                    "calibration_count": int(r["valid_count"]),
                    "valid_count": int(r["valid_count"]),
                    "record_count": int(r["record_count"]),
                    "updated_at": float(r["updated_at"]),
                }
                for r in rows
            ]
            total = sum(int(r["valid_count"]) for r in rows)
            return {"rounds": rounds, "total_calibration_count": total}

    def calibration_count(self, lot_id: str, round_id: str | None = None) -> int:
        """Return the exact-once calibration sample count for a round (or lot total)."""
        counts = self.get_calibration_counts(lot_id, round_id)
        if round_id is not None:
            rounds = counts["rounds"]
            return int(rounds[0]["calibration_count"]) if rounds else 0
        return int(counts["total_calibration_count"])

    def on_baseline_rolled_back(self, target_version: int) -> int:
        """Revoke round effective revisions bound to a rolled-away baseline."""
        with self._lock:
            return self._registry.round_revoke_for_baseline(target_version)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_ingest_key(
        self,
        lot_id: str,
        round_id: str,
        record: CanonicalCellRecord,
        raw: dict[str, Any],
        fingerprint: str,
    ) -> str:
        for field in EXPLICIT_KEY_FIELDS:
            value = raw.get(field)
            if value is not None and str(value).strip():
                return f"ext:{lot_id}|{round_id}|{record.cell_id}|{field}={str(value).strip()}"
        return f"cnt:{round_id}:{fingerprint}"

    @staticmethod
    def _grade_row_to_view(row: dict[str, Any]) -> RoundGradeView:
        is_effective = int(row.get("is_effective", 1)) == 1
        release_state = str(row.get("release_state") or ReleaseState.EARLY.value)
        lifecycle = GradeLifecycle.EFFECTIVE.value if is_effective else GradeLifecycle.REVOKED.value
        reason_codes = tuple(json.loads(str(row.get("reason_codes_json", "[]"))))
        return RoundGradeView(
            revision_key=str(row["revision_key"]),
            lot_id=str(row["lot_id"]),
            round_id=str(row["round_id"]),
            cell_id=str(row["cell_id"]),
            sequence_no=int(row["sequence_no"]),
            baseline_version=int(row["baseline_version"]),
            grade=str(row["grade"]),
            lifecycle=lifecycle,
            release_state=release_state,
            released=release_state == ReleaseState.RELEASED.value and is_effective,
            confidence=float(row["confidence"]),
            top_probability=float(row["top_probability"]),
            drift_level=str(row["drift_level"]),
            is_ood=bool(int(row["is_ood"])),
            tail_preserved=bool(int(row["tail_preserved"])),
            reason_codes=reason_codes,
            revision=int(row.get("revision", 1) or 1),
            evidence_hash=str(row["evidence_hash"]),
            revoke_reason=str(row["revoke_reason"]) if row.get("revoke_reason") else None,
            created_at=float(row["created_at"]),
            updated_at=float(row["created_at"]),
        )
