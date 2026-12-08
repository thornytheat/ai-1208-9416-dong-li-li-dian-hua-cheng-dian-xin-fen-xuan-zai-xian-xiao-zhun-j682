"""Numerically stable cell grade probability calibration and OOD detection package."""

from .contracts import (
    CalibrationAuditSummary,
    CalibrationParams,
    CalibratorErrorCode,
    GradeProbabilityResult,
)
from .service import (
    GradeCalibratorService,
    safe_entropy,
    stable_sigmoid,
    stable_softmax,
)

__all__ = [
    "CalibrationAuditSummary",
    "CalibrationParams",
    "CalibratorErrorCode",
    "GradeCalibratorService",
    "GradeProbabilityResult",
    "safe_entropy",
    "stable_sigmoid",
    "stable_softmax",
]
