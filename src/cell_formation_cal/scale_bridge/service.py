"""Per-line thermal compensation, canonical unit guarding, and affine-invariant scaling."""

from __future__ import annotations

import math

from ..cell_ingest.contracts import CanonicalCellRecord
from ..welford_moments.contracts import CellMomentProfile, MomentSnapshot
from ..welford_moments.service import StreamingMoment, safe_z_score
from .contracts import (
    AffineChannelTransform,
    LineThermalProfile,
    NormalizedCellFeatures,
    ScaleErrorCode,
)

DEGENERATE_STD_EPS = 1e-12


def standardize_affine_series(values: list[float] | tuple[float, ...], clip_limit: float = 12.0) -> tuple[list[float], MomentSnapshot]:
    """Standardize a finite numeric sequence invariant to positive affine scale and shift."""
    moment = StreamingMoment()
    for val in values:
        moment.update(val)
    snap = moment.snapshot()
    standardized = [safe_z_score(v, snap, clip_limit=clip_limit) for v in values]
    return standardized, snap


class ScaleBridgeService:
    """Bridges per-line thermal/scale drift into baseline-aligned standardized cell features."""

    def __init__(
        self,
        baseline_version: int = 1,
        line_profiles: dict[str, LineThermalProfile] | None = None,
        ref_means: tuple[float, float, float] = (0.245, 3.295, 282.5),
        ref_stds: tuple[float, float, float] = (0.018, 0.012, 2.4),
    ) -> None:
        self._baseline_version = baseline_version
        self._line_profiles: dict[str, LineThermalProfile] = dict(line_profiles or {})
        self._ref_means = ref_means
        self._ref_stds = ref_stds
        self._validate_ref_stds(ref_stds)

    @staticmethod
    def _validate_ref_stds(ref_stds: tuple[float, float, float]) -> None:
        for idx, std in enumerate(ref_stds):
            if not math.isfinite(std) or std <= 0.0:
                raise ValueError(f"{ScaleErrorCode.INVALID_SCALE_FACTOR.value}: ref_stds[{idx}]={std!r}")

    @property
    def baseline_version(self) -> int:
        return self._baseline_version

    @property
    def reference_means(self) -> tuple[float, float, float]:
        return self._ref_means

    @property
    def reference_stds(self) -> tuple[float, float, float]:
        return self._ref_stds

    def bind_baseline(
        self,
        baseline_version: int,
        ref_means: tuple[float, float, float],
        ref_stds: tuple[float, float, float],
        line_profiles: dict[str, LineThermalProfile] | None = None,
    ) -> None:
        """Bind scale bridge parameters to an active registry baseline transaction version."""
        if baseline_version < 1:
            raise ValueError(f"{ScaleErrorCode.BASELINE_VERSION_MISMATCH.value}: invalid version {baseline_version}")
        self._validate_ref_stds(ref_stds)
        self._baseline_version = baseline_version
        self._ref_means = ref_means
        self._ref_stds = ref_stds
        if line_profiles is not None:
            self._line_profiles = dict(line_profiles)

    def get_line_profile(self, line_id: str) -> LineThermalProfile:
        return self._line_profiles.get(line_id, LineThermalProfile(line_id=line_id))

    def verify_canonical_units(self, record: CanonicalCellRecord) -> None:
        """Ensure incoming canonical record carries consistent plant units with no cross-line unit mixing."""
        profile = self.get_line_profile(record.line_id)
        checks = (
            ("ir", record.ir_channel.canonical_unit, profile.expected_ir_unit),
            ("ocv", record.ocv_channel.canonical_unit, profile.expected_ocv_unit),
            ("cap", record.cap_channel.canonical_unit, profile.expected_cap_unit),
            ("temp", record.temp_channel.canonical_unit, profile.expected_temp_unit),
        )
        for name, actual, expected in checks:
            if actual != expected:
                raise ValueError(
                    f"{ScaleErrorCode.UNIT_MIXING_DETECTED.value}: channel={name} actual={actual!r} expected={expected!r}"
                )

    def apply_thermal_compensation(self, record: CanonicalCellRecord) -> tuple[float, float, float]:
        """Compensate IR, OCV, and capacity back to line reference ambient temperature."""
        if not record.is_complete_valid:
            raise ValueError(f"{ScaleErrorCode.INCOMPLETE_RECORD.value}: cell_id={record.cell_id}")
        self.verify_canonical_units(record)
        profile = self.get_line_profile(record.line_id)
        assert record.ir_mohm is not None
        assert record.ocv_v is not None
        assert record.cap_ah is not None
        assert record.ambient_temp_c is not None
        delta_t = record.ambient_temp_c - profile.temp_ref_c
        ir_comp = record.ir_mohm - profile.ir_temp_coeff * delta_t
        ocv_comp = record.ocv_v - profile.ocv_temp_coeff * delta_t
        cap_comp = record.cap_ah - profile.cap_temp_coeff * delta_t
        return ir_comp, ocv_comp, cap_comp

    def fit_channel_transforms(
        self,
        profile: CellMomentProfile,
        shrunk_means: tuple[float, float, float] | None = None,
        shrunk_stds: tuple[float, float, float] | None = None,
    ) -> tuple[AffineChannelTransform, AffineChannelTransform, AffineChannelTransform]:
        """Build per-channel affine normalization transforms from streaming moments or shrunk estimates."""
        snaps = (profile.ir, profile.ocv, profile.cap)
        names = ("ir", "ocv", "cap")
        transforms: list[AffineChannelTransform] = []
        for idx, (name, snap) in enumerate(zip(names, snaps)):
            mean = shrunk_means[idx] if shrunk_means is not None else snap.mean
            std = shrunk_stds[idx] if shrunk_stds is not None else snap.std
            is_deg = snap.is_degenerate and shrunk_stds is None
            if std <= DEGENERATE_STD_EPS:
                is_deg = True
            transforms.append(
                AffineChannelTransform(
                    channel_name=name,
                    mean=mean,
                    std=std,
                    is_degenerate=is_deg,
                    ref_mean=self._ref_means[idx],
                    ref_std=self._ref_stds[idx],
                )
            )
        return transforms[0], transforms[1], transforms[2]

    def _transform_scalar(self, value: float, transform: AffineChannelTransform, clip_limit: float = 12.0) -> tuple[float, float]:
        diff = value - transform.mean
        if transform.std <= DEGENERATE_STD_EPS:
            z = 0.0 if abs(diff) <= DEGENERATE_STD_EPS else math.copysign(clip_limit, diff)
        else:
            z = max(-clip_limit, min(clip_limit, diff / transform.std))
        bridged = transform.ref_mean + transform.ref_std * z
        return z, bridged

    def normalize_record(
        self,
        record: CanonicalCellRecord,
        transforms: tuple[AffineChannelTransform, AffineChannelTransform, AffineChannelTransform],
        expected_baseline_version: int | None = None,
    ) -> NormalizedCellFeatures:
        """Transform one valid record into baseline-aligned z-scores and bridged physical metrics."""
        if expected_baseline_version is not None and expected_baseline_version != self._baseline_version:
            raise ValueError(
                f"{ScaleErrorCode.BASELINE_VERSION_MISMATCH.value}: expected={expected_baseline_version} active={self._baseline_version}"
            )
        ir_comp, ocv_comp, cap_comp = self.apply_thermal_compensation(record)
        z_ir, b_ir = self._transform_scalar(ir_comp, transforms[0])
        z_ocv, b_ocv = self._transform_scalar(ocv_comp, transforms[1])
        z_cap, b_cap = self._transform_scalar(cap_comp, transforms[2])
        deg = tuple(t.channel_name for t in transforms if t.is_degenerate)
        return NormalizedCellFeatures(
            cell_id=record.cell_id,
            lot_id=record.lot_id,
            line_id=record.line_id,
            baseline_version=self._baseline_version,
            ir_temp_comp=ir_comp,
            ocv_temp_comp=ocv_comp,
            cap_temp_comp=cap_comp,
            z_ir=z_ir,
            z_ocv=z_ocv,
            z_cap=z_cap,
            bridged_ir_mohm=b_ir,
            bridged_ocv_v=b_ocv,
            bridged_cap_ah=b_cap,
            degenerate_channels=deg,
        )

    def normalize_batch_affine(
        self,
        records: list[CanonicalCellRecord],
        expected_baseline_version: int | None = None,
    ) -> list[NormalizedCellFeatures]:
        """Compute purely batch-affine standardized features invariant to positive scale and shift."""
        if expected_baseline_version is not None and expected_baseline_version != self._baseline_version:
            raise ValueError(
                f"{ScaleErrorCode.BASELINE_VERSION_MISMATCH.value}: expected={expected_baseline_version} active={self._baseline_version}"
            )
        valid_records = [r for r in records if r.is_complete_valid]
        if not valid_records:
            return []

        comp_triples = [self.apply_thermal_compensation(r) for r in valid_records]
        m_ir = StreamingMoment()
        m_ocv = StreamingMoment()
        m_cap = StreamingMoment()
        for ir_c, ocv_c, cap_c in comp_triples:
            m_ir.update(ir_c)
            m_ocv.update(ocv_c)
            m_cap.update(cap_c)

        snaps = (m_ir.snapshot(), m_ocv.snapshot(), m_cap.snapshot())
        names = ("ir", "ocv", "cap")
        transforms = tuple(
            AffineChannelTransform(
                channel_name=names[i],
                mean=snaps[i].mean,
                std=snaps[i].std,
                is_degenerate=snaps[i].is_degenerate,
                ref_mean=self._ref_means[i],
                ref_std=self._ref_stds[i],
            )
            for i in range(3)
        )
        t_triple = (transforms[0], transforms[1], transforms[2])
        return [self.normalize_record(r, t_triple, expected_baseline_version=self._baseline_version) for r in valid_records]
