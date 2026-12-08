"""Low-sample cohort shrinkage and selection-bias stabilization package."""

from .contracts import (
    CohortShrinkageReport,
    PlantChannelPrior,
    PlantPriorSpec,
    ShrinkageErrorCode,
    ShrinkageMode,
    ShrunkChannelEstimate,
)
from .service import CohortShrinkageEngine

__all__ = [
    "CohortShrinkageEngine",
    "CohortShrinkageReport",
    "PlantChannelPrior",
    "PlantPriorSpec",
    "ShrinkageErrorCode",
    "ShrinkageMode",
    "ShrunkChannelEstimate",
]
