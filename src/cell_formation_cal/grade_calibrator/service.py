"""Overflow-safe probability calibration, temperature scaling, and OOD flagging."""

from __future__ import annotations

import math

from ..cohort_shrink.contracts import CohortShrinkageReport
from ..scale_bridge.contracts import NormalizedCellFeatures
from .contracts import (
    CalibrationAuditSummary,
    CalibrationParams,
    CalibratorErrorCode,
    GradeProbabilityResult,
)

GRADE_LABELS: tuple[str, ...] = ("A+", "A", "B", "SCRAP")


def stable_sigmoid(logit: float) -> float:
    """Compute logistic sigmoid without overflow or underflow on extreme logits."""
    if not math.isfinite(logit):
        raise ValueError(f"{CalibratorErrorCode.NON_FINITE_LOGIT.value}: logit={logit!r}")
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-logit))
    if logit < -700.0:
        return 0.0
    ex = math.exp(logit)
    return ex / (1.0 + ex)


def stable_softmax(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    """Compute temperature-scaled softmax safely under arbitrarily large positive/negative logits."""
    if not logits:
        raise ValueError(f"{CalibratorErrorCode.EMPTY_LOGITS.value}: empty logits mapping")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"{CalibratorErrorCode.INVALID_TEMPERATURE.value}: temperature={temperature!r}")

    scaled: dict[str, float] = {}
    max_val = -float("inf")
    for label, raw in logits.items():
        if not math.isfinite(raw):
            raise ValueError(f"{CalibratorErrorCode.NON_FINITE_LOGIT.value}: label={label} raw={raw!r}")
        val = raw / temperature
        scaled[label] = val
        if val > max_val:
            max_val = val

    weights: dict[str, float] = {}
    total = 0.0
    for label, val in scaled.items():
        shifted = val - max_val
        w = 0.0 if shifted < -745.0 else math.exp(shifted)
        weights[label] = w
        total += w

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return {label: uniform for label in logits}

    return {label: w / total for label, w in weights.items()}


def safe_entropy(probabilities: dict[str, float]) -> float:
    """Compute Shannon entropy in nats safely when probabilities hit zero."""
    ent = 0.0
    for prob in probabilities.values():
        if prob > 1e-15:
            ent -= prob * math.log(prob)
    return max(0.0, ent)


class GradeCalibratorService:
    """Version-bound cell grade calibrator producing probabilities, confidence, and OOD flags."""

    def __init__(self, params: CalibrationParams | None = None) -> None:
        self._params = params or CalibrationParams()

    @property
    def params(self) -> CalibrationParams:
        return self._params

    @property
    def baseline_version(self) -> int:
        return self._params.baseline_version

    def bind_baseline(self, params: CalibrationParams) -> None:
        """Bind calibrator parameters to a published or rolled-back baseline version."""
        self._params = params

    def compute_raw_logits(self, features: NormalizedCellFeatures) -> tuple[float, dict[str, float], float]:
        """Map standardized cell features into grade logits and radial OOD z-distance."""
        p = self._params
        z_ir = features.z_ir
        z_ocv = features.z_ocv
        z_cap = features.z_cap

        quality_index = p.w_ir * z_ir + p.w_ocv * z_ocv + p.w_cap * z_cap
        sq_dist = z_ir * z_ir + z_ocv * z_ocv + z_cap * z_cap
        ood_distance = math.sqrt(sq_dist)

        # Penalize extreme radial deviation on high grades while elevating SCRAP
        outlier_penalty = 0.35 * max(0.0, sq_dist - 4.0)
        logit_a_plus = 1.45 * quality_index + p.a_plus_offset - 0.55 * outlier_penalty
        logit_a = 0.65 * quality_index + p.a_offset - 0.25 * outlier_penalty
        logit_b = -0.35 * quality_index + p.b_offset - 0.15 * max(0.0, sq_dist - 9.0)
        logit_scrap = -1.25 * quality_index + p.scrap_offset + 0.65 * outlier_penalty

        raw_logits = {
            "A+": logit_a_plus,
            "A": logit_a,
            "B": logit_b,
            "SCRAP": logit_scrap,
        }
        return quality_index, raw_logits, ood_distance

    def calibrate_cell(
        self,
        features: NormalizedCellFeatures,
        shrinkage: CohortShrinkageReport | None = None,
        expected_baseline_version: int | None = None,
    ) -> GradeProbabilityResult:
        """Produce calibrated grade probabilities, confidence score, and OOD flag for one cell."""
        active_ver = self._params.baseline_version
        if expected_baseline_version is not None and expected_baseline_version != active_ver:
            raise ValueError(
                f"{CalibratorErrorCode.BASELINE_VERSION_MISMATCH.value}: expected={expected_baseline_version} active={active_ver}"
            )
        if features.baseline_version != active_ver:
            raise ValueError(
                f"{CalibratorErrorCode.BASELINE_VERSION_MISMATCH.value}: features={features.baseline_version} active={active_ver}"
            )

        quality_index, raw_logits, ood_distance = self.compute_raw_logits(features)

        # Gently relax temperature on very sparse lots to avoid overconfident early scores
        effective_temp = self._params.temperature
        reliability = 1.0
        if shrinkage is not None:
            reliability = (
                shrinkage.ir.reliability_ratio
                + shrinkage.ocv.reliability_ratio
                + shrinkage.cap.reliability_ratio
            ) / 3.0
            effective_temp = self._params.temperature * (1.0 + 0.35 * (1.0 - reliability))

        probs = stable_softmax(raw_logits, temperature=effective_temp)
        ordered = sorted(probs.items(), key=lambda item: (-item[1], GRADE_LABELS.index(item[0])))
        top_grade, top_prob = ordered[0]
        second_prob = ordered[1][1] if len(ordered) > 1 else 0.0
        margin_top2 = max(0.0, top_prob - second_prob)

        ent = safe_entropy(probs)
        max_ent = math.log(len(GRADE_LABELS))
        norm_certainty = 1.0 - (ent / max_ent) if max_ent > 0.0 else 1.0

        is_ood = ood_distance >= self._params.ood_z_threshold
        ood_dampener = 0.55 if is_ood else 1.0
        confidence = max(0.0, min(1.0, (0.65 * top_prob + 0.35 * norm_certainty) * (0.75 + 0.25 * reliability) * ood_dampener))

        return GradeProbabilityResult(
            cell_id=features.cell_id,
            lot_id=features.lot_id,
            baseline_version=active_ver,
            quality_index=quality_index,
            raw_logits=raw_logits,
            probabilities=probs,
            top_grade=top_grade,
            top_probability=top_prob,
            margin_top2=margin_top2,
            confidence=confidence,
            entropy=ent,
            ood_distance=ood_distance,
            is_ood=is_ood,
        )

    def calibrate_extreme_logits(self, raw_logits: dict[str, float]) -> dict[str, float]:
        """Direct helper to calibrate arbitrary extreme logit vectors safely."""
        return stable_softmax(raw_logits, temperature=self._params.temperature)

    def summarize_batch(self, results: list[GradeProbabilityResult]) -> CalibrationAuditSummary:
        """Aggregate mean confidence, entropy, and OOD rate across a batch of calibrated cells."""
        n = len(results)
        if n == 0:
            return CalibrationAuditSummary(
                baseline_version=self._params.baseline_version,
                sample_count=0,
                mean_confidence=0.0,
                mean_entropy=0.0,
                ood_count=0,
                ood_rate=0.0,
            )
        mean_conf = sum(r.confidence for r in results) / n
        mean_ent = sum(r.entropy for r in results) / n
        ood_count = sum(1 for r in results if r.is_ood)
        return CalibrationAuditSummary(
            baseline_version=self._params.baseline_version,
            sample_count=n,
            mean_confidence=mean_conf,
            mean_entropy=mean_ent,
            ood_count=ood_count,
            ood_rate=ood_count / n,
        )
