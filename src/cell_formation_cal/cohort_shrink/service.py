"""Empirical Bayes and variance-adaptive low-sample shrinkage for formation cohorts."""

from __future__ import annotations

import math

from ..welford_moments.contracts import CellMomentProfile, MomentSnapshot
from .contracts import (
    CohortShrinkageReport,
    PlantChannelPrior,
    PlantPriorSpec,
    ShrinkageMode,
    ShrunkChannelEstimate,
)


def _default_prior_spec(baseline_version: int = 1) -> PlantPriorSpec:
    return PlantPriorSpec(
        baseline_version=baseline_version,
        ir=PlantChannelPrior("ir", prior_mean=0.245, prior_std=0.018, prior_strength=16.0, min_effective_std=0.002),
        ocv=PlantChannelPrior("ocv", prior_mean=3.295, prior_std=0.012, prior_strength=16.0, min_effective_std=0.001),
        cap=PlantChannelPrior("cap", prior_mean=282.5, prior_std=2.4, prior_strength=16.0, min_effective_std=0.2),
        selection_bias_gamma=0.25,
    )


class CohortShrinkageEngine:
    """Stabilizes sparse lot moment estimates toward plant priors and dampens early-ramp bias."""

    def __init__(self, prior_spec: PlantPriorSpec | None = None) -> None:
        self._prior_spec = prior_spec or _default_prior_spec()

    @property
    def prior_spec(self) -> PlantPriorSpec:
        return self._prior_spec

    def update_prior_spec(self, prior_spec: PlantPriorSpec) -> None:
        """Update plant prior specification when baseline version advances or rolls back."""
        self._prior_spec = prior_spec

    def shrink_channel(
        self,
        snapshot: MomentSnapshot,
        prior: PlantChannelPrior,
        selection_bias_gamma: float | None = None,
    ) -> ShrunkChannelEstimate:
        """Compute variance-adaptive posterior mean and pooled std for a single channel."""
        gamma = self._prior_spec.selection_bias_gamma if selection_bias_gamma is None else selection_bias_gamma
        n = snapshot.count
        prior_var = prior.prior_std * prior.prior_std

        if n <= 0:
            return ShrunkChannelEstimate(
                channel_name=prior.channel_name,
                sample_count=0,
                raw_mean=prior.prior_mean,
                raw_std=prior.prior_std,
                shrunk_mean=prior.prior_mean,
                bias_adjusted_mean=prior.prior_mean,
                shrunk_std=max(prior.prior_std, prior.min_effective_std),
                shrinkage_weight=0.0,
                reliability_ratio=0.0,
                mode=ShrinkageMode.PRIOR_ONLY,
            )

        k0 = prior.prior_strength
        if k0 <= 0.0:
            base_weight = 1.0
        else:
            base_weight = n / (n + k0)

        # Adapt weight down when tiny sample exhibits unusually noisy spread relative to plant prior
        if n >= 2 and snapshot.sample_variance > 0.0:
            noise_ratio = snapshot.sample_variance / max(prior_var, 1e-18)
            adaptive_k = k0 * max(1.0, min(4.0, math.sqrt(noise_ratio)))
            weight = n / (n + adaptive_k) if adaptive_k > 0.0 else 1.0
            mode = ShrinkageMode.VARIANCE_ADAPTIVE
        else:
            weight = base_weight
            mode = ShrinkageMode.EMPIRICAL_BAYES

        weight = max(0.0, min(1.0, weight))
        shrunk_mean = prior.prior_mean + weight * (snapshot.mean - prior.prior_mean)

        # Ramp-phase selection-bias dampener: early finishing cells can skew away from lot average;
        # dampens residual deviation proportionally to remaining prior fraction (1 - weight).
        residual = shrunk_mean - prior.prior_mean
        ramp_factor = (1.0 - weight) * gamma
        bias_adjusted_mean = shrunk_mean - ramp_factor * residual

        # Pooled posterior variance combines prior variance, within-lot variance, and between-mean shift
        effective_k = max(k0, 1.0)
        total_dof = effective_k + n
        between_shift_sq = (snapshot.mean - prior.prior_mean) ** 2
        between_term = (effective_k * n / total_dof) * between_shift_sq
        posterior_var = (effective_k * prior_var + snapshot.m2 + between_term) / total_dof
        shrunk_std = max(prior.min_effective_std, math.sqrt(max(0.0, posterior_var)))

        reliability = n / (n + max(k0, 1.0))
        return ShrunkChannelEstimate(
            channel_name=prior.channel_name,
            sample_count=n,
            raw_mean=snapshot.mean,
            raw_std=snapshot.std,
            shrunk_mean=shrunk_mean,
            bias_adjusted_mean=bias_adjusted_mean,
            shrunk_std=shrunk_std,
            shrinkage_weight=weight,
            reliability_ratio=reliability,
            mode=mode,
        )

    def shrink_cohort(self, profile: CellMomentProfile) -> CohortShrinkageReport:
        """Produce stabilized cohort estimates for all three formation channels."""
        ir_est = self.shrink_channel(profile.ir, self._prior_spec.ir)
        ocv_est = self.shrink_channel(profile.ocv, self._prior_spec.ocv)
        cap_est = self.shrink_channel(profile.cap, self._prior_spec.cap)

        avg_weight = (ir_est.shrinkage_weight + ocv_est.shrinkage_weight + cap_est.shrinkage_weight) / 3.0
        eff_n = profile.count * avg_weight + (1.0 - avg_weight) * min(
            self._prior_spec.ir.prior_strength,
            self._prior_spec.ocv.prior_strength,
            self._prior_spec.cap.prior_strength,
        )
        return CohortShrinkageReport(
            lot_id=profile.lot_id,
            baseline_version=self._prior_spec.baseline_version,
            sample_count=profile.count,
            effective_sample_size=eff_n,
            ir=ir_est,
            ocv=ocv_est,
            cap=cap_est,
        )

    def blend_cross_cohort_means(
        self,
        cohort_profiles: list[CellMomentProfile],
    ) -> dict[str, CohortShrinkageReport]:
        """Compute plant-anchored shrunk summaries across multiple active formation lots."""
        results: dict[str, CohortShrinkageReport] = {}
        for profile in cohort_profiles:
            results[profile.lot_id] = self.shrink_cohort(profile)
        return results

    def estimate_minimum_lot_size_for_weight(self, target_weight: float) -> int:
        """Compute minimum sample count needed to achieve a desired empirical weight."""
        if not (0.0 < target_weight < 1.0):
            raise ValueError("target_weight must be strictly between 0 and 1")
        max_strength = max(
            self._prior_spec.ir.prior_strength,
            self._prior_spec.ocv.prior_strength,
            self._prior_spec.cap.prior_strength,
        )
        if max_strength <= 0.0:
            return 1
        needed = max_strength * target_weight / (1.0 - target_weight)
        return max(1, math.ceil(needed))
