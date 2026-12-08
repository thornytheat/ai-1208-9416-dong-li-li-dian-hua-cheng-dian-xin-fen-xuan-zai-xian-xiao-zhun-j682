"""Data contracts for sliding-window lot drift detection and alerting."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DriftAlertLevel(str, Enum):
    """Graded severity levels for formation lot distribution drift."""

    NONE = "NONE"
    WATCH = "WATCH"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class DriftErrorCode(str, Enum):
    """Typed errors raised by drift detector configuration or version checks."""

    INVALID_WINDOW_SIZE = "DRIFT_INVALID_WINDOW_SIZE"
    INVALID_BIN_COUNT = "DRIFT_INVALID_BIN_COUNT"
    BASELINE_VERSION_MISMATCH = "DRIFT_BASELINE_VERSION_MISMATCH"
    INVALID_THRESHOLDS = "DRIFT_INVALID_THRESHOLDS"


@dataclass(frozen=True)
class DriftConfig:
    """Version-bound configuration for sliding-window lot drift detection."""

    baseline_version: int = 1
    window_size: int = 128
    num_bins: int = 8
    smoothing_alpha: float = 0.5
    watch_threshold: float = 0.12
    warning_threshold: float = 0.24
    critical_threshold: float = 0.40
    min_samples_for_alert: int = 6

    def __post_init__(self) -> None:
        if self.window_size < 2:
            raise ValueError(f"{DriftErrorCode.INVALID_WINDOW_SIZE.value}: {self.window_size}")
        if self.num_bins < 3:
            raise ValueError(f"{DriftErrorCode.INVALID_BIN_COUNT.value}: {self.num_bins}")
        if self.smoothing_alpha <= 0.0:
            raise ValueError("smoothing_alpha must be > 0")
        if not (0.0 < self.watch_threshold < self.warning_threshold < self.critical_threshold):
            raise ValueError(f"{DriftErrorCode.INVALID_THRESHOLDS.value}: thresholds must be strictly increasing")


@dataclass(frozen=True)
class ChannelDriftMetric:
    """Distribution shift summary for one normalized channel over a sliding window."""

    channel_name: str
    sample_count: int
    psi: float
    js_divergence: float
    mean_shift_z: float
    window_std: float
    empty_bin_count: int
    is_degenerate_window: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "channel_name": self.channel_name,
            "sample_count": self.sample_count,
            "psi": round(self.psi, 6),
            "js_divergence": round(self.js_divergence, 6),
            "mean_shift_z": round(self.mean_shift_z, 6),
            "window_std": round(self.window_std, 6),
            "empty_bin_count": self.empty_bin_count,
            "is_degenerate_window": self.is_degenerate_window,
        }


@dataclass(frozen=True)
class LotDriftAssessment:
    """Lot-level sliding-window drift assessment bound to an active baseline version."""

    lot_id: str
    baseline_version: int
    window_count: int
    alert_level: DriftAlertLevel
    composite_score: float
    ir: ChannelDriftMetric
    ocv: ChannelDriftMetric
    cap: ChannelDriftMetric
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "baseline_version": self.baseline_version,
            "window_count": self.window_count,
            "alert_level": self.alert_level.value,
            "composite_score": round(self.composite_score, 6),
            "ir": self.ir.to_dict(),
            "ocv": self.ocv.to_dict(),
            "cap": self.cap.to_dict(),
            "reasons": list(self.reasons),
        }
