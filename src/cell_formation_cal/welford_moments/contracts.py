"""Data contracts for streaming moments and covariance tracking."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MomentErrorCode(str, Enum):
    """Error codes raised by streaming moment accumulators."""

    EMPTY_ACCUMULATOR = "MOMENT_EMPTY_ACCUMULATOR"
    NON_FINITE_INPUT = "MOMENT_NON_FINITE_INPUT"
    RETRACT_UNDERFLOW = "MOMENT_RETRACT_UNDERFLOW"
    LOT_MISMATCH = "MOMENT_LOT_MISMATCH"


@dataclass(frozen=True)
class MomentSnapshot:
    """Immutable point-in-time univariate moment summary."""

    count: int
    mean: float
    m2: float
    variance: float
    sample_variance: float
    std: float
    min_val: float | None
    max_val: float | None
    origin_shift: float

    @property
    def is_degenerate(self) -> bool:
        return self.count <= 1 or self.variance <= 1e-18

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "sample_variance": self.sample_variance,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class CovarianceSnapshot:
    """Immutable bivariate covariance and correlation summary."""

    count: int
    mean_x: float
    mean_y: float
    co_moment: float
    covariance: float
    sample_covariance: float
    correlation: float
    std_x: float
    std_y: float

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean_x": self.mean_x,
            "mean_y": self.mean_y,
            "covariance": self.covariance,
            "sample_covariance": self.sample_covariance,
            "correlation": self.correlation,
            "std_x": self.std_x,
            "std_y": self.std_y,
        }


@dataclass(frozen=True)
class CellMomentProfile:
    """Aggregated 3-channel statistical profile for a battery formation lot."""

    lot_id: str
    count: int
    ir: MomentSnapshot
    ocv: MomentSnapshot
    cap: MomentSnapshot
    cov_ir_cap: CovarianceSnapshot
    cov_ocv_cap: CovarianceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "count": self.count,
            "ir": self.ir.to_dict(),
            "ocv": self.ocv.to_dict(),
            "cap": self.cap.to_dict(),
            "cov_ir_cap": self.cov_ir_cap.to_dict(),
            "cov_ocv_cap": self.cov_ocv_cap.to_dict(),
        }
