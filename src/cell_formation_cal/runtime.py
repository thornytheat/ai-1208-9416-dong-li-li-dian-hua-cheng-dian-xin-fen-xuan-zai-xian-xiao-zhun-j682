"""Top-level runtime coordinator propagating baseline versions across all 8 domain modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any

from .binning_arbiter import ArbiterReason, BinningArbiterService, GradingPolicy
from .cell_ingest import BufferPolicy, CellTelemetryIngestor
from .cell_registry import BaselineRecord, CellRegistryStore
from .cohort_shrink import CohortShrinkageEngine, PlantChannelPrior, PlantPriorSpec
from .grade_calibrator import CalibrationParams, GradeCalibratorService
from .lot_drift import DriftConfig, LotDriftDetector
from .scale_bridge import LineThermalProfile, ScaleBridgeService
from .welford_moments import LotMomentTracker

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[2] / "configs" / "profile.json"
DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "sample_workload.json"


def _load_profile(profile_path: Path | None = None) -> dict[str, Any]:
    path = profile_path or DEFAULT_PROFILE_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


class CellFormationRuntime:
    """Coordinates ingestion, moments, calibration, drift detection, arbitration, and persistence."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        profile_path: Path | None = None,
    ) -> None:
        resolved_dir = Path(
            data_dir
            if data_dir is not None
            else os.environ.get("APP_DATA_DIR", "/tmp/cell_formation_cal_data")
        )
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir = resolved_dir
        self._profile = _load_profile(profile_path)
        self._lock = threading.RLock()

        buf_cfg = self._profile.get("buffer_policy", {})
        line_cfg_raw = self._profile.get("line_profiles", {})
        line_default_units: dict[str, dict[str, str]] = {}
        self._line_profiles: dict[str, LineThermalProfile] = {}
        for line_id, cfg in line_cfg_raw.items():
            line_default_units[line_id] = {
                "default_ir_unit": str(cfg.get("default_ir_unit", "mOhm")),
                "default_ocv_unit": str(cfg.get("default_ocv_unit", "V")),
                "default_cap_unit": str(cfg.get("default_cap_unit", "Ah")),
            }
            self._line_profiles[line_id] = LineThermalProfile(
                line_id=line_id,
                temp_ref_c=float(cfg.get("temp_ref_c", 25.0)),
                ir_temp_coeff=float(cfg.get("ir_temp_coeff", 0.0012)),
                ocv_temp_coeff=float(cfg.get("ocv_temp_coeff", -0.0004)),
                cap_temp_coeff=float(cfg.get("cap_temp_coeff", 0.08)),
            )

        self._registry = CellRegistryStore(self._data_dir / "cell_formation_registry.db")
        self._ingestor = CellTelemetryIngestor(
            policy=BufferPolicy(
                max_buffered_records=int(buf_cfg.get("max_buffered_records", 4096)),
                max_lateness_seconds=float(buf_cfg.get("max_lateness_seconds", 600.0)),
                dedup_window_size=int(buf_cfg.get("dedup_window_size", 8192)),
            ),
            line_default_units=line_default_units,
        )
        self._lot_moments: dict[str, LotMomentTracker] = {}
        self._bridge = ScaleBridgeService(baseline_version=1, line_profiles=self._line_profiles)
        self._shrink = CohortShrinkageEngine()
        self._calibrator = GradeCalibratorService()
        self._drift = LotDriftDetector()
        self._arbiter = BinningArbiterService()

        active = self._registry.get_active_baseline()
        self._sync_baseline_state(active, reset_drift_windows=False)

    def close(self) -> None:
        with self._lock:
            self._registry.close()

    @property
    def active_baseline_version(self) -> int:
        return self._registry.get_active_baseline().version

    def _sync_baseline_state(self, baseline: BaselineRecord, reset_drift_windows: bool = True) -> None:
        """Propagate active baseline version and parameters across bridge, shrink, calibrator, drift, arbiter."""
        p = baseline.payload
        ref_means_raw = p.get("ref_means", [0.245, 3.295, 282.5])
        ref_stds_raw = p.get("ref_stds", [0.018, 0.012, 2.4])
        ref_means = (float(ref_means_raw[0]), float(ref_means_raw[1]), float(ref_means_raw[2]))
        ref_stds = (float(ref_stds_raw[0]), float(ref_stds_raw[1]), float(ref_stds_raw[2]))
        ver = baseline.version

        self._bridge.bind_baseline(
            baseline_version=ver,
            ref_means=ref_means,
            ref_stds=ref_stds,
            line_profiles=self._line_profiles,
        )
        prior_strength = float(p.get("prior_strength", 16.0))
        self._shrink.update_prior_spec(
            PlantPriorSpec(
                baseline_version=ver,
                ir=PlantChannelPrior("ir", ref_means[0], ref_stds[0], prior_strength=prior_strength, min_effective_std=0.002),
                ocv=PlantChannelPrior("ocv", ref_means[1], ref_stds[1], prior_strength=prior_strength, min_effective_std=0.001),
                cap=PlantChannelPrior("cap", ref_means[2], ref_stds[2], prior_strength=prior_strength, min_effective_std=0.2),
                selection_bias_gamma=float(p.get("selection_bias_gamma", 0.25)),
            )
        )
        self._calibrator.bind_baseline(
            CalibrationParams(
                baseline_version=ver,
                temperature=float(p.get("temperature", 1.15)),
                ood_z_threshold=float(p.get("ood_z_threshold", 4.2)),
            )
        )
        self._drift.bind_baseline(
            DriftConfig(
                baseline_version=ver,
                watch_threshold=float(p.get("drift_watch", 0.12)),
                warning_threshold=float(p.get("drift_warning", 0.24)),
                critical_threshold=float(p.get("drift_critical", 0.40)),
            ),
            reset_windows=reset_drift_windows,
        )
        self._arbiter.bind_baseline(
            GradingPolicy(
                baseline_version=ver,
                a_plus_min_prob=float(p.get("a_plus_min_prob", 0.55)),
                a_min_prob=float(p.get("a_min_prob", 0.65)),
                b_min_prob=float(p.get("b_min_prob", 0.50)),
                tail_guard_min_prob=float(p.get("tail_guard_min_prob", 0.72)),
                tail_guard_min_margin=float(p.get("tail_guard_min_margin", 0.30)),
            )
        )

    def health_status(self) -> dict[str, object]:
        with self._lock:
            active = self._registry.get_active_baseline()
            return {
                "status": "ok",
                "active_baseline_version": active.version,
                "active_baseline_name": active.name,
                "journal_mode": self._registry.journal_mode,
                "buffered_records": self._ingestor.total_buffered_records,
                "tracked_lots": len(self._lot_moments),
            }

    def ingest_telemetry(self, lot_id: str, raw_records: list[dict[str, Any]]) -> dict[str, object]:
        """Run full 8-module telemetry ingestion, calibration, drift, and grading workflow."""
        if not lot_id.strip():
            raise ValueError("lot_id must be non-empty")
        with self._lock:
            active_ver = self._registry.get_active_baseline().version
            summary = self._ingestor.ingest_batch(lot_id, raw_records)
            tracker = self._lot_moments.setdefault(lot_id, LotMomentTracker(lot_id))

            valid_new = [
                rec
                for rec in summary.records
                if rec.is_complete_valid and rec.status.value in ("ACCEPTED", "LATE_ACCEPTED")
            ]
            for rec in valid_new:
                ir_c, ocv_c, cap_c = self._bridge.apply_thermal_compensation(rec)
                tracker.update(ir_c, ocv_c, cap_c)

            profile = tracker.profile()
            shrink_report = self._shrink.shrink_cohort(profile)
            transforms = self._bridge.fit_channel_transforms(
                profile,
                shrunk_means=shrink_report.shrunk_means(),
                shrunk_stds=shrink_report.shrunk_stds(),
            )

            decisions_out: list[dict[str, object]] = []
            latest_drift = self._drift.get_latest_assessment(lot_id)

            for rec in summary.records:
                if rec.status.value in ("DUPLICATE", "DROPPED_TOO_LATE"):
                    continue
                if rec.is_complete_valid:
                    feats = self._bridge.normalize_record(rec, transforms, expected_baseline_version=active_ver)
                    cal = self._calibrator.calibrate_cell(
                        feats,
                        shrinkage=shrink_report,
                        expected_baseline_version=active_ver,
                    )
                    latest_drift = self._drift.observe(feats, expected_baseline_version=active_ver)
                    decision = self._arbiter.decide_cell(rec, cal, latest_drift)
                else:
                    decision = self._arbiter.decide_quarantined(rec, latest_drift.alert_level)
                self._registry.record_decision(decision)
                decisions_out.append(decision.to_dict())

            self._registry.save_drift_assessment(latest_drift)
            return {
                "lot_id": lot_id,
                "baseline_version": active_ver,
                "ingest": {
                    "accepted": summary.accepted,
                    "late_accepted": summary.late_accepted,
                    "duplicates": summary.duplicates,
                    "quarantined": summary.quarantined,
                    "dropped_too_late": summary.dropped_too_late,
                    "evicted_overflow": summary.evicted_overflow,
                    "watermark_ts": summary.watermark_ts,
                },
                "shrinkage": shrink_report.to_dict(),
                "drift": latest_drift.to_dict(),
                "decisions": decisions_out,
            }

    def get_lot_grades(self, lot_id: str, include_invalidated: bool = False) -> dict[str, object]:
        with self._lock:
            decisions = self._registry.list_lot_decisions(lot_id, include_invalidated=include_invalidated)
            counts: dict[str, int] = {"A+": 0, "A": 0, "B": 0, "HOLD": 0, "SCRAP": 0}
            for item in decisions:
                if not item["invalidated"]:
                    grade = str(item["grade"])
                    counts[grade] = counts.get(grade, 0) + 1
            return {
                "lot_id": lot_id,
                "active_baseline_version": self.active_baseline_version,
                "total_returned": len(decisions),
                "active_grade_counts": counts,
                "decisions": decisions,
            }

    def get_lot_drift(self, lot_id: str) -> dict[str, object]:
        with self._lock:
            persisted = self._registry.get_drift_snapshot(lot_id)
            if persisted is not None and int(persisted.get("baseline_version", -1)) == self.active_baseline_version:
                return persisted
            return self._drift.get_latest_assessment(lot_id).to_dict()

    def publish_baseline(
        self,
        name: str,
        payload: dict[str, object],
        expected_version: int,
        notes: str = "",
    ) -> dict[str, object]:
        with self._lock:
            record = self._registry.publish_baseline(
                name=name,
                payload=payload,
                expected_version=expected_version,
                notes=notes,
            )
            self._sync_baseline_state(record, reset_drift_windows=True)
            return record.to_dict()

    def rollback_baseline(self, target_version: int) -> dict[str, object]:
        with self._lock:
            result = self._registry.rollback_baseline(target_version)
            active = self._registry.get_active_baseline()
            self._arbiter.invalidate_for_rollback(target_version)
            self._sync_baseline_state(active, reset_drift_windows=True)
            return result.to_dict()

    def retract_late_sample(self, lot_id: str, cell_id: str) -> dict[str, object]:
        """Retract a faulty/late record and coordinate stale-state invalidation across modules."""
        with self._lock:
            prior = self._ingestor.retract_cell(lot_id, cell_id)
            if prior is None:
                return {"lot_id": lot_id, "cell_id": cell_id, "retracted": False, "invalidated_decisions": 0}

            if prior.is_complete_valid and lot_id in self._lot_moments:
                ir_c, ocv_c, cap_c = self._bridge.apply_thermal_compensation(prior)
                tracker = self._lot_moments[lot_id]
                if tracker.count > 0:
                    tracker.retract(ir_c, ocv_c, cap_c)

            self._drift.retract_cell(lot_id, cell_id)
            self._arbiter.invalidate_lot(lot_id, ArbiterReason.INVALIDATED_BY_RETRACTION)
            invalidated = self._registry.invalidate_lot_decisions(lot_id, ArbiterReason.INVALIDATED_BY_RETRACTION)
            return {
                "lot_id": lot_id,
                "cell_id": cell_id,
                "retracted": True,
                "invalidated_decisions": invalidated,
                "remaining_moment_count": self._lot_moments[lot_id].count if lot_id in self._lot_moments else 0,
            }

    def run_demo_scenario(self) -> dict[str, object]:
        """Execute representative multi-unit formation batch, baseline upgrade, and rollback demo."""
        if DEFAULT_FIXTURE_PATH.exists():
            fixture = json.loads(DEFAULT_FIXTURE_PATH.read_text(encoding="utf-8"))
            lot_id = str(fixture["lot_id"])
            records = list(fixture["records"])
        else:
            lot_id = "LOT-DEMO-01"
            records = [
                {
                    "cell_id": f"DEMO-{i:03d}",
                    "lot_id": lot_id,
                    "line_id": "LINE-A",
                    "event_ts": 1733640100.0 + i * 5.0,
                    "sequence_no": i + 1,
                    "ir_value": 0.242 + (i % 3) * 0.004,
                    "ir_unit": "mOhm",
                    "ocv_value": 3.296,
                    "ocv_unit": "V",
                    "cap_value": 283.0,
                    "cap_unit": "Ah",
                    "ambient_temp_c": 25.3,
                }
                for i in range(6)
            ]

        first_pass = self.ingest_telemetry(lot_id, records)
        active_ver = self.active_baseline_version
        published = self.publish_baseline(
            name=f"lfp-280ah-cal-v{active_ver + 1}",
            payload={"temperature": 1.05, "a_plus_min_prob": 0.58},
            expected_version=active_ver,
            notes="demo online recalibration",
        )
        line_b_pass = self.ingest_telemetry(
            "LOT-DEMO-LINE-B",
            [
                {
                    "cell_id": "LB-001",
                    "lot_id": "LOT-DEMO-LINE-B",
                    "line_id": "LINE-B",
                    "event_ts": 1733640300.0,
                    "sequence_no": 1,
                    "ir_value": 0.000239,
                    "ir_unit": "Ohm",
                    "ocv_value": 3299.0,
                    "ocv_unit": "mV",
                    "cap_value": 284500.0,
                    "cap_unit": "mAh",
                    "ambient_temp_c": 27.0,
                }
            ],
        )
        rollback = self.rollback_baseline(active_ver)
        return {
            "demo": "cell_formation_cal",
            "lot_a_summary": {
                "lot_id": lot_id,
                "ingest": first_pass["ingest"],
                "drift_alert": first_pass["drift"]["alert_level"],
                "decision_count": len(first_pass["decisions"]),
            },
            "published_baseline_version": published["version"],
            "line_b_decision": line_b_pass["decisions"][0] if line_b_pass["decisions"] else None,
            "rollback": rollback,
            "health": self.health_status(),
        }
