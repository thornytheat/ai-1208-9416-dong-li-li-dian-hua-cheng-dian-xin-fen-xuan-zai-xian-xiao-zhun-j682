"""Sliding-window lot distribution drift monitor resilient to empty bins and constant lots."""

from __future__ import annotations

from collections import deque
import math

from ..scale_bridge.contracts import NormalizedCellFeatures
from ..welford_moments.contracts import MomentSnapshot
from .contracts import (
    ChannelDriftMetric,
    DriftAlertLevel,
    DriftConfig,
    DriftErrorCode,
    LotDriftAssessment,
)


def _std_normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _build_reference_bins(num_bins: int, low: float = -3.0, high: float = 3.0) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build bin interior edges and analytical standard-normal reference probabilities."""
    step = (high - low) / (num_bins - 2)
    edges = tuple(low + i * step for i in range(num_bins - 1))
    probs: list[float] = []
    prev_cdf = 0.0
    for edge in edges:
        cdf = _std_normal_cdf(edge)
        probs.append(max(1e-6, cdf - prev_cdf))
        prev_cdf = cdf
    probs.append(max(1e-6, 1.0 - prev_cdf))
    total = sum(probs)
    return edges, tuple(p / total for p in probs)


def _assign_bin(value: float, edges: tuple[float, ...]) -> int:
    for idx, edge in enumerate(edges):
        if value < edge:
            return idx
    return len(edges)


def compute_smoothed_psi_and_js(
    values: list[float] | tuple[float, ...],
    num_bins: int = 8,
    smoothing_alpha: float = 0.5,
) -> tuple[float, float, int]:
    """Compute Laplace-smoothed PSI and Jensen-Shannon divergence with zero-bin safety."""
    edges, ref_probs = _build_reference_bins(num_bins)
    counts = [0] * num_bins
    for val in values:
        if math.isfinite(val):
            counts[_assign_bin(val, edges)] += 1

    empty_bins = sum(1 for c in counts if c == 0)
    n = sum(counts)
    if n == 0:
        return 0.0, 0.0, num_bins

    denom = n + num_bins * smoothing_alpha
    obs_probs = [(c + smoothing_alpha) / denom for c in counts]

    psi = 0.0
    js = 0.0
    for p_obs, p_ref in zip(obs_probs, ref_probs):
        p_o = max(p_obs, 1e-12)
        p_r = max(p_ref, 1e-12)
        psi += (p_o - p_r) * math.log(p_o / p_r)
        mid = 0.5 * (p_o + p_r)
        js += 0.5 * p_o * math.log(p_o / mid) + 0.5 * p_r * math.log(p_r / mid)

    return max(0.0, psi), max(0.0, js), empty_bins


class LotDriftDetector:
    """Tracks per-lot sliding windows of standardized features and issues graded drift alerts."""

    def __init__(self, config: DriftConfig | None = None) -> None:
        self._config = config or DriftConfig()
        self._windows: dict[str, deque[tuple[str, float, float, float]]] = {}
        self._assessments: dict[str, LotDriftAssessment] = {}

    @property
    def config(self) -> DriftConfig:
        return self._config

    @property
    def baseline_version(self) -> int:
        return self._config.baseline_version

    def bind_baseline(self, config: DriftConfig, reset_windows: bool = True) -> None:
        """Bind detector to a new baseline version, clearing stale windows on version change."""
        version_changed = config.baseline_version != self._config.baseline_version
        self._config = config
        if reset_windows and version_changed:
            self._windows.clear()
            self._assessments.clear()

    def invalidate_lot(self, lot_id: str) -> None:
        """Discard cached window and assessment for a lot after rollback or sample retraction."""
        self._windows.pop(lot_id, None)
        self._assessments.pop(lot_id, None)

    def retract_cell(self, lot_id: str, cell_id: str) -> bool:
        """Remove a retracted cell from the lot sliding window and recompute assessment."""
        win = self._windows.get(lot_id)
        if not win:
            return False
        filtered = deque((item for item in win if item[0] != cell_id), maxlen=self._config.window_size)
        removed = len(filtered) != len(win)
        if removed:
            self._windows[lot_id] = filtered
            self.assess_lot(lot_id)
        return removed

    def observe(
        self,
        features: NormalizedCellFeatures,
        expected_baseline_version: int | None = None,
    ) -> LotDriftAssessment:
        """Append one normalized cell vector to the lot sliding window and update drift assessment."""
        active_ver = self._config.baseline_version
        if expected_baseline_version is not None and expected_baseline_version != active_ver:
            raise ValueError(
                f"{DriftErrorCode.BASELINE_VERSION_MISMATCH.value}: expected={expected_baseline_version} active={active_ver}"
            )
        if features.baseline_version != active_ver:
            raise ValueError(
                f"{DriftErrorCode.BASELINE_VERSION_MISMATCH.value}: features={features.baseline_version} active={active_ver}"
            )
        win = self._windows.setdefault(features.lot_id, deque(maxlen=self._config.window_size))
        win.append((features.cell_id, features.z_ir, features.z_ocv, features.z_cap))
        return self.assess_lot(features.lot_id)

    def load_round_window(
        self,
        round_key: str,
        rows: list[tuple[str, float, float, float]],
    ) -> LotDriftAssessment:
        """Load a complete round's feature rows and assess drift exactly once.

        Round settlement is a pure function of the full same-round evidence set, so the
        window is not bounded by the streaming ``window_size`` and the PSI/JS metrics are
        computed a single time instead of after every append.
        """
        self._windows[round_key] = deque(rows)
        return self.assess_lot(round_key)

    def _compute_channel_metric(self, channel_name: str, values: list[float]) -> ChannelDriftMetric:
        n = len(values)
        if n == 0:
            return ChannelDriftMetric(
                channel_name=channel_name,
                sample_count=0,
                psi=0.0,
                js_divergence=0.0,
                mean_shift_z=0.0,
                window_std=0.0,
                empty_bin_count=self._config.num_bins,
                is_degenerate_window=True,
            )

        mean_z = sum(values) / n
        var_z = sum((v - mean_z) ** 2 for v in values) / n
        std_z = math.sqrt(max(0.0, var_z))
        is_deg = n <= 1 or std_z <= 1e-9

        psi, js, empty_bins = compute_smoothed_psi_and_js(
            values,
            num_bins=self._config.num_bins,
            smoothing_alpha=self._config.smoothing_alpha,
        )
        return ChannelDriftMetric(
            channel_name=channel_name,
            sample_count=n,
            psi=psi,
            js_divergence=js,
            mean_shift_z=mean_z,
            window_std=std_z,
            empty_bin_count=empty_bins,
            is_degenerate_window=is_deg,
        )

    def assess_lot(self, lot_id: str, moment_hint: MomentSnapshot | None = None) -> LotDriftAssessment:
        """Evaluate current sliding-window drift severity for a lot."""
        win = self._windows.get(lot_id)
        rows = list(win) if win else []
        n = len(rows)

        ir_m = self._compute_channel_metric("ir", [r[1] for r in rows])
        ocv_m = self._compute_channel_metric("ocv", [r[2] for r in rows])
        cap_m = self._compute_channel_metric("cap", [r[3] for r in rows])

        reasons: list[str] = []
        if n < self._config.min_samples_for_alert:
            assessment = LotDriftAssessment(
                lot_id=lot_id,
                baseline_version=self._config.baseline_version,
                window_count=n,
                alert_level=DriftAlertLevel.NONE,
                composite_score=0.0,
                ir=ir_m,
                ocv=ocv_m,
                cap=cap_m,
                reasons=("INSUFFICIENT_WINDOW_SAMPLES",),
            )
            self._assessments[lot_id] = assessment
            return assessment

        channel_scores: list[float] = []
        degenerate_count = 0
        for metric in (ir_m, ocv_m, cap_m):
            mean_component = abs(metric.mean_shift_z) * 0.14
            if metric.is_degenerate_window:
                degenerate_count += 1
                # Avoid false critical alarm when constant lot sits tightly at nominal reference center
                score = min(0.16, 0.25 * metric.js_divergence) + mean_component
                reasons.append(f"DEGENERATE_CONSTANT_{metric.channel_name.upper()}")
            else:
                score = 0.45 * metric.js_divergence + 0.18 * min(metric.psi, 2.5) + mean_component
            channel_scores.append(score)

        if moment_hint is not None and moment_hint.is_degenerate:
            reasons.append("MOMENT_HINT_DEGENERATE")

        composite = 0.55 * max(channel_scores) + 0.45 * (sum(channel_scores) / 3.0)

        if composite >= self._config.critical_threshold:
            level = DriftAlertLevel.CRITICAL
            reasons.append("CRITICAL_DISTRIBUTION_SHIFT")
        elif composite >= self._config.warning_threshold:
            level = DriftAlertLevel.WARNING
            reasons.append("WARNING_DISTRIBUTION_SHIFT")
        elif composite >= self._config.watch_threshold or degenerate_count == 3:
            level = DriftAlertLevel.WATCH
            reasons.append("WATCH_SHIFT_OR_FROZEN_SPREAD")
        else:
            level = DriftAlertLevel.NONE

        assessment = LotDriftAssessment(
            lot_id=lot_id,
            baseline_version=self._config.baseline_version,
            window_count=n,
            alert_level=level,
            composite_score=composite,
            ir=ir_m,
            ocv=ocv_m,
            cap=cap_m,
            reasons=tuple(dict.fromkeys(reasons)),
        )
        self._assessments[lot_id] = assessment
        return assessment

    def get_latest_assessment(self, lot_id: str) -> LotDriftAssessment:
        """Return latest cached drift assessment or evaluate current window on demand."""
        cached = self._assessments.get(lot_id)
        if cached is not None and cached.baseline_version == self._config.baseline_version:
            return cached
        return self.assess_lot(lot_id)
