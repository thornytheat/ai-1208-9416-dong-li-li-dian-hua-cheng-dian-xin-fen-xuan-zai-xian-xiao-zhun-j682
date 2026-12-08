"""Streaming Welford moments and parallel Chan merge package."""

from .contracts import (
    CellMomentProfile,
    CovarianceSnapshot,
    MomentErrorCode,
    MomentSnapshot,
)
from .service import (
    LotMomentTracker,
    StreamingCovariance,
    StreamingMoment,
    safe_z_score,
)

__all__ = [
    "CellMomentProfile",
    "CovarianceSnapshot",
    "LotMomentTracker",
    "MomentErrorCode",
    "MomentSnapshot",
    "StreamingCovariance",
    "StreamingMoment",
    "safe_z_score",
]
