"""Data contracts for per-line thermal compensation and scale normalization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ScaleErrorCode(str, Enum):
    """Typed errors for unit consistency and scale normalization checks."""

    UNIT_MIXING_DETECTED = "SCALE_UNIT_MIXING_DETECTED"
    INVALID_SCALE_FACTOR = "SCALE_INVALID_SCALE_FACTOR"
    BASELINE_VERSION_MISMATCH = "SCALE_BASELINE_VERSION_MISMATCH"
    INCOMPLETE_RECORD = "SCALE_INCOMPLETE_RECORD"


@dataclass(frozen=True)
class LineThermalProfile:
    """Thermal drift coefficients and unit guard metadata for one formation line."""

    line_id: str
    temp_ref_c: float = 25.0
    ir_temp_coeff: float = 0.0012
    ocv_temp_coeff: float = -0.0004
    cap_temp_coeff: float = 0.08
    expected_ir_unit: str = "mOhm"
    expected_ocv_unit: str = "V"
    expected_cap_unit: str = "Ah"
    expected_temp_unit: str = "C"

    def to_dict(self) -> dict[str, object]:
        return {
            "line_id": self.line_id,
            "temp_ref_c": self.temp_ref_c,
            "ir_temp_coeff": self.ir_temp_coeff,
            "ocv_temp_coeff": self.ocv_temp_coeff,
            "cap_temp_coeff": self.cap_temp_coeff,
            "expected_ir_unit": self.expected_ir_unit,
            "expected_ocv_unit": self.expected_ocv_unit,
            "expected_cap_unit": self.expected_cap_unit,
        }


@dataclass(frozen=True)
class AffineChannelTransform:
    """Fitted affine standardization parameters for a single measurement channel."""

    channel_name: str
    mean: float
    std: float
    is_degenerate: bool
    ref_mean: float
    ref_std: float

    def to_dict(self) -> dict[str, object]:
        return {
            "channel_name": self.channel_name,
            "mean": self.mean,
            "std": self.std,
            "is_degenerate": self.is_degenerate,
            "ref_mean": self.ref_mean,
            "ref_std": self.ref_std,
        }


@dataclass(frozen=True)
class NormalizedCellFeatures:
    """Line-aligned and scale-normalized feature vector for one cell."""

    cell_id: str
    lot_id: str
    line_id: str
    baseline_version: int
    ir_temp_comp: float
    ocv_temp_comp: float
    cap_temp_comp: float
    z_ir: float
    z_ocv: float
    z_cap: float
    bridged_ir_mohm: float
    bridged_ocv_v: float
    bridged_cap_ah: float
    degenerate_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "lot_id": self.lot_id,
            "line_id": self.line_id,
            "baseline_version": self.baseline_version,
            "ir_temp_comp": self.ir_temp_comp,
            "ocv_temp_comp": self.ocv_temp_comp,
            "cap_temp_comp": self.cap_temp_comp,
            "z_ir": self.z_ir,
            "z_ocv": self.z_ocv,
            "z_cap": self.z_cap,
            "bridged_ir_mohm": self.bridged_ir_mohm,
            "bridged_ocv_v": self.bridged_ocv_v,
            "bridged_cap_ah": self.bridged_cap_ah,
            "degenerate_channels": list(self.degenerate_channels),
        }
