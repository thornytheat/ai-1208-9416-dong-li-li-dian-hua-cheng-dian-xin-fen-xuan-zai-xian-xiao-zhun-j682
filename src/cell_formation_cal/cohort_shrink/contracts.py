"""Data contracts for low-sample cohort shrinkage and plant prior blending."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ShrinkageMode(str, Enum):
    """Mode used to blend observed lot statistics with plant priors."""

    PRIOR_ONLY = "PRIOR_ONLY"
    EMPIRICAL_BAYES = "EMPIRICAL_BAYES"
    VARIANCE_ADAPTIVE = "VARIANCE_ADAPTIVE"


class ShrinkageErrorCode(str, Enum):
    """Typed errors raised during shrinkage configuration or estimation."""

    INVALID_PRIOR_STD = "SHRINK_INVALID_PRIOR_STD"
    INVALID_PRIOR_STRENGTH = "SHRINK_INVALID_PRIOR_STRENGTH"
    INVALID_BIAS_GAMMA = "SHRINK_INVALID_BIAS_GAMMA"


@dataclass(frozen=True)
class PlantChannelPrior:
    """Historical plant distribution prior for one battery electrical channel."""

    channel_name: str
    prior_mean: float
    prior_std: float
    prior_strength: float = 16.0
    min_effective_std: float = 1e-4

    def __post_init__(self) -> None:
        if self.prior_std <= 0.0:
            raise ValueError(f"{ShrinkageErrorCode.INVALID_PRIOR_STD.value}: {self.channel_name}")
        if self.prior_strength < 0.0:
            raise ValueError(f"{ShrinkageErrorCode.INVALID_PRIOR_STRENGTH.value}: {self.channel_name}")
        if self.min_effective_std <= 0.0:
            raise ValueError(f"{ShrinkageErrorCode.INVALID_PRIOR_STD.value}: min_effective_std")


@dataclass(frozen=True)
class PlantPriorSpec:
    """Plant-wide 3-channel prior configuration bound to a baseline version."""

    baseline_version: int
    ir: PlantChannelPrior
    ocv: PlantChannelPrior
    cap: PlantChannelPrior
    selection_bias_gamma: float = 0.25

    def __post_init__(self) -> None:
        if not (0.0 <= self.selection_bias_gamma <= 1.0):
            raise ValueError(f"{ShrinkageErrorCode.INVALID_BIAS_GAMMA.value}: {self.selection_bias_gamma}")


@dataclass(frozen=True)
class ShrunkChannelEstimate:
    """Stabilized channel mean and spread after shrinkage and ramp-bias damping."""

    channel_name: str
    sample_count: int
    raw_mean: float
    raw_std: float
    shrunk_mean: float
    bias_adjusted_mean: float
    shrunk_std: float
    shrinkage_weight: float
    reliability_ratio: float
    mode: ShrinkageMode

    def to_dict(self) -> dict[str, object]:
        return {
            "channel_name": self.channel_name,
            "sample_count": self.sample_count,
            "raw_mean": self.raw_mean,
            "raw_std": self.raw_std,
            "shrunk_mean": self.shrunk_mean,
            "bias_adjusted_mean": self.bias_adjusted_mean,
            "shrunk_std": self.shrunk_std,
            "shrinkage_weight": self.shrinkage_weight,
            "reliability_ratio": self.reliability_ratio,
            "mode": self.mode.value,
        }


@dataclass(frozen=True)
class CohortShrinkageReport:
    """Lot-level shrinkage outcome across all three formation measurement channels."""

    lot_id: str
    baseline_version: int
    sample_count: int
    effective_sample_size: float
    ir: ShrunkChannelEstimate
    ocv: ShrunkChannelEstimate
    cap: ShrunkChannelEstimate

    def shrunk_means(self) -> tuple[float, float, float]:
        return (self.ir.bias_adjusted_mean, self.ocv.bias_adjusted_mean, self.cap.bias_adjusted_mean)

    def shrunk_stds(self) -> tuple[float, float, float]:
        return (self.ir.shrunk_std, self.ocv.shrunk_std, self.cap.shrunk_std)

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "baseline_version": self.baseline_version,
            "sample_count": self.sample_count,
            "effective_sample_size": self.effective_sample_size,
            "ir": self.ir.to_dict(),
            "ocv": self.ocv.to_dict(),
            "cap": self.cap.to_dict(),
        }
