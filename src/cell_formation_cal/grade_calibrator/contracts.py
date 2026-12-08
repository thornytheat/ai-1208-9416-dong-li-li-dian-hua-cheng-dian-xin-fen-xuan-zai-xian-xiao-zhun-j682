"""Data contracts for grade probability calibration and OOD flagging."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CalibratorErrorCode(str, Enum):
    """Typed errors raised by probability calibration routines."""

    INVALID_TEMPERATURE = "CAL_INVALID_TEMPERATURE"
    BASELINE_VERSION_MISMATCH = "CAL_BASELINE_VERSION_MISMATCH"
    NON_FINITE_LOGIT = "CAL_NON_FINITE_LOGIT"
    EMPTY_LOGITS = "CAL_EMPTY_LOGITS"


@dataclass(frozen=True)
class CalibrationParams:
    """Version-bound logistic and temperature-scaling calibration parameters."""

    baseline_version: int = 1
    temperature: float = 1.15
    w_ir: float = -1.35
    w_ocv: float = 1.15
    w_cap: float = 1.45
    ood_z_threshold: float = 4.2
    a_plus_offset: float = 0.85
    a_offset: float = 1.35
    b_offset: float = 0.35
    scrap_offset: float = -2.6

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"{CalibratorErrorCode.INVALID_TEMPERATURE.value}: {self.temperature}")
        if self.ood_z_threshold <= 0.0:
            raise ValueError("ood_z_threshold must be > 0")


@dataclass(frozen=True)
class GradeProbabilityResult:
    """Calibrated grade distribution, confidence, and OOD assessment for one cell."""

    cell_id: str
    lot_id: str
    baseline_version: int
    quality_index: float
    raw_logits: dict[str, float]
    probabilities: dict[str, float]
    top_grade: str
    top_probability: float
    margin_top2: float
    confidence: float
    entropy: float
    ood_distance: float
    is_ood: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "lot_id": self.lot_id,
            "baseline_version": self.baseline_version,
            "quality_index": round(self.quality_index, 6),
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
            "top_grade": self.top_grade,
            "top_probability": round(self.top_probability, 6),
            "margin_top2": round(self.margin_top2, 6),
            "confidence": round(self.confidence, 6),
            "entropy": round(self.entropy, 6),
            "ood_distance": round(self.ood_distance, 6),
            "is_ood": self.is_ood,
        }


@dataclass(frozen=True)
class CalibrationAuditSummary:
    """Batch-level summary of calibration confidence and OOD rate."""

    baseline_version: int
    sample_count: int
    mean_confidence: float
    mean_entropy: float
    ood_count: int
    ood_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_version": self.baseline_version,
            "sample_count": self.sample_count,
            "mean_confidence": round(self.mean_confidence, 6),
            "mean_entropy": round(self.mean_entropy, 6),
            "ood_count": self.ood_count,
            "ood_rate": round(self.ood_rate, 6),
        }
