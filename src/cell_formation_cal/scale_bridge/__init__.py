"""Per-line thermal and affine scale normalization package."""

from .contracts import (
    AffineChannelTransform,
    LineThermalProfile,
    NormalizedCellFeatures,
    ScaleErrorCode,
)
from .service import ScaleBridgeService, standardize_affine_series

__all__ = [
    "AffineChannelTransform",
    "LineThermalProfile",
    "NormalizedCellFeatures",
    "ScaleBridgeService",
    "ScaleErrorCode",
    "standardize_affine_series",
]
