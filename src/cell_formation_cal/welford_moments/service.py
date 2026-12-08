"""Origin-shifted Welford streaming moments, Chan parallel merge, and safe z-score helpers."""

from __future__ import annotations

import math

from .contracts import (
    CellMomentProfile,
    CovarianceSnapshot,
    MomentErrorCode,
    MomentSnapshot,
)

ZERO_STD_EPS = 1e-12


def _require_finite(value: float, label: str = "value") -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{MomentErrorCode.NON_FINITE_INPUT.value}: non-finite {label}={value!r}")
    return float(value)


def safe_z_score(value: float, snapshot: MomentSnapshot, clip_limit: float = 12.0) -> float:
    """Compute standardized deviation safely even when sample variance is zero."""
    val = _require_finite(value, "value")
    if snapshot.count == 0:
        return 0.0
    diff = val - snapshot.mean
    if snapshot.std <= ZERO_STD_EPS:
        if abs(diff) <= ZERO_STD_EPS:
            return 0.0
        return math.copysign(clip_limit, diff)
    z = diff / snapshot.std
    return max(-clip_limit, min(clip_limit, z))


class StreamingMoment:
    """Single-pass origin-shifted Welford accumulator with exact parallel merge and retraction."""

    def __init__(self) -> None:
        self._count: int = 0
        self._origin: float = 0.0
        self._shifted_mean: float = 0.0
        self._m2: float = 0.0
        self._min_val: float | None = None
        self._max_val: float | None = None

    @property
    def count(self) -> int:
        return self._count

    @property
    def mean(self) -> float:
        if self._count == 0:
            return 0.0
        return self._origin + self._shifted_mean

    @property
    def variance(self) -> float:
        if self._count == 0:
            return 0.0
        return max(0.0, self._m2 / self._count)

    @property
    def sample_variance(self) -> float:
        if self._count < 2:
            return 0.0
        return max(0.0, self._m2 / (self._count - 1))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def update(self, value: float) -> None:
        """Incorporate one finite observation using origin-shifted Welford recurrence."""
        x = _require_finite(value, "value")
        if self._count == 0:
            self._count = 1
            self._origin = x
            self._shifted_mean = 0.0
            self._m2 = 0.0
            self._min_val = x
            self._max_val = x
            return

        u = x - self._origin
        self._count += 1
        delta = u - self._shifted_mean
        self._shifted_mean += delta / self._count
        delta2 = u - self._shifted_mean
        self._m2 = max(0.0, self._m2 + delta * delta2)
        if self._min_val is None or x < self._min_val:
            self._min_val = x
        if self._max_val is None or x > self._max_val:
            self._max_val = x

    def update_many(self, values: list[float] | tuple[float, ...]) -> None:
        """Incorporate a sequence of finite observations."""
        for v in values:
            self.update(v)

    def retract(self, value: float) -> None:
        """Remove a previously incorporated finite observation cleanly."""
        x = _require_finite(value, "value")
        if self._count <= 0:
            raise ValueError(f"{MomentErrorCode.RETRACT_UNDERFLOW.value}: accumulator is empty")
        if self._count == 1:
            self._count = 0
            self._origin = 0.0
            self._shifted_mean = 0.0
            self._m2 = 0.0
            self._min_val = None
            self._max_val = None
            return

        u = x - self._origin
        old_mean = self._shifted_mean
        new_count = self._count - 1
        new_mean = (self._count * old_mean - u) / new_count
        self._m2 = max(0.0, self._m2 - (u - old_mean) * (u - new_mean))
        self._shifted_mean = new_mean
        self._count = new_count

    def merge(self, other: StreamingMoment) -> StreamingMoment:
        """Combine two accumulators using Chan's parallel merge with origin rebasing."""
        merged = StreamingMoment()
        if self._count == 0 and other._count == 0:
            return merged
        if self._count == 0:
            merged._count = other._count
            merged._origin = other._origin
            merged._shifted_mean = other._shifted_mean
            merged._m2 = other._m2
            merged._min_val = other._min_val
            merged._max_val = other._max_val
            return merged
        if other._count == 0:
            merged._count = self._count
            merged._origin = self._origin
            merged._shifted_mean = self._shifted_mean
            merged._m2 = self._m2
            merged._min_val = self._min_val
            merged._max_val = self._max_val
            return merged

        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b

        base_origin = self._origin
        mean_a = self._shifted_mean
        mean_b_rebased = (other._origin - base_origin) + other._shifted_mean
        delta = mean_b_rebased - mean_a

        merged._count = n_total
        merged._origin = base_origin
        merged._shifted_mean = mean_a + delta * (n_b / n_total)
        merged._m2 = max(0.0, self._m2 + other._m2 + (delta * delta) * (n_a * n_b) / n_total)
        merged._min_val = min(self._min_val, other._min_val) if (self._min_val is not None and other._min_val is not None) else None
        merged._max_val = max(self._max_val, other._max_val) if (self._max_val is not None and other._max_val is not None) else None
        return merged

    def snapshot(self) -> MomentSnapshot:
        """Return an immutable snapshot of current moment statistics."""
        return MomentSnapshot(
            count=self._count,
            mean=self.mean,
            m2=self._m2,
            variance=self.variance,
            sample_variance=self.sample_variance,
            std=self.std,
            min_val=self._min_val,
            max_val=self._max_val,
            origin_shift=self._origin,
        )


class StreamingCovariance:
    """Single-pass origin-shifted bivariate covariance accumulator with parallel merge."""

    def __init__(self) -> None:
        self._count: int = 0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0
        self._mean_x: float = 0.0
        self._mean_y: float = 0.0
        self._m2_x: float = 0.0
        self._m2_y: float = 0.0
        self._c_xy: float = 0.0

    @property
    def count(self) -> int:
        return self._count

    def update(self, x_val: float, y_val: float) -> None:
        """Incorporate a finite (x, y) observation pair."""
        x = _require_finite(x_val, "x")
        y = _require_finite(y_val, "y")
        if self._count == 0:
            self._count = 1
            self._origin_x = x
            self._origin_y = y
            self._mean_x = 0.0
            self._mean_y = 0.0
            self._m2_x = 0.0
            self._m2_y = 0.0
            self._c_xy = 0.0
            return

        ux = x - self._origin_x
        uy = y - self._origin_y
        self._count += 1
        dx = ux - self._mean_x
        dy = uy - self._mean_y
        self._mean_x += dx / self._count
        self._mean_y += dy / self._count
        dx2 = ux - self._mean_x
        dy2 = uy - self._mean_y
        self._m2_x = max(0.0, self._m2_x + dx * dx2)
        self._m2_y = max(0.0, self._m2_y + dy * dy2)
        self._c_xy += dx * dy2

    def retract(self, x_val: float, y_val: float) -> None:
        """Remove a previously incorporated (x, y) observation pair."""
        x = _require_finite(x_val, "x")
        y = _require_finite(y_val, "y")
        if self._count <= 0:
            raise ValueError(f"{MomentErrorCode.RETRACT_UNDERFLOW.value}: covariance accumulator is empty")
        if self._count == 1:
            self._count = 0
            self._origin_x = 0.0
            self._origin_y = 0.0
            self._mean_x = 0.0
            self._mean_y = 0.0
            self._m2_x = 0.0
            self._m2_y = 0.0
            self._c_xy = 0.0
            return

        ux = x - self._origin_x
        uy = y - self._origin_y
        old_mx = self._mean_x
        old_my = self._mean_y
        new_count = self._count - 1
        new_mx = (self._count * old_mx - ux) / new_count
        new_my = (self._count * old_my - uy) / new_count
        self._m2_x = max(0.0, self._m2_x - (ux - old_mx) * (ux - new_mx))
        self._m2_y = max(0.0, self._m2_y - (uy - old_my) * (uy - new_my))
        self._c_xy -= (ux - old_mx) * (uy - new_my)
        self._mean_x = new_mx
        self._mean_y = new_my
        self._count = new_count

    def merge(self, other: StreamingCovariance) -> StreamingCovariance:
        """Merge two bivariate covariance accumulators using parallel co-moment merging."""
        merged = StreamingCovariance()
        if self._count == 0 and other._count == 0:
            return merged
        if self._count == 0:
            merged._count = other._count
            merged._origin_x = other._origin_x
            merged._origin_y = other._origin_y
            merged._mean_x = other._mean_x
            merged._mean_y = other._mean_y
            merged._m2_x = other._m2_x
            merged._m2_y = other._m2_y
            merged._c_xy = other._c_xy
            return merged
        if other._count == 0:
            merged._count = self._count
            merged._origin_x = self._origin_x
            merged._origin_y = self._origin_y
            merged._mean_x = self._mean_x
            merged._mean_y = self._mean_y
            merged._m2_x = self._m2_x
            merged._m2_y = self._m2_y
            merged._c_xy = self._c_xy
            return merged

        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b
        base_ox = self._origin_x
        base_oy = self._origin_y
        mx_b = (other._origin_x - base_ox) + other._mean_x
        my_b = (other._origin_y - base_oy) + other._mean_y
        dx = mx_b - self._mean_x
        dy = my_b - self._mean_y

        merged._count = n_total
        merged._origin_x = base_ox
        merged._origin_y = base_oy
        merged._mean_x = self._mean_x + dx * (n_b / n_total)
        merged._mean_y = self._mean_y + dy * (n_b / n_total)
        merged._m2_x = max(0.0, self._m2_x + other._m2_x + (dx * dx) * (n_a * n_b) / n_total)
        merged._m2_y = max(0.0, self._m2_y + other._m2_y + (dy * dy) * (n_a * n_b) / n_total)
        merged._c_xy = self._c_xy + other._c_xy + (dx * dy) * (n_a * n_b) / n_total
        return merged

    def snapshot(self) -> CovarianceSnapshot:
        """Return immutable covariance and correlation summary with zero-variance protection."""
        if self._count == 0:
            return CovarianceSnapshot(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        var_x = max(0.0, self._m2_x / self._count)
        var_y = max(0.0, self._m2_y / self._count)
        std_x = math.sqrt(var_x)
        std_y = math.sqrt(var_y)
        cov = self._c_xy / self._count
        sample_cov = self._c_xy / (self._count - 1) if self._count >= 2 else 0.0
        denom = std_x * std_y
        if denom <= ZERO_STD_EPS:
            corr = 0.0
        else:
            corr = max(-1.0, min(1.0, cov / denom))
        return CovarianceSnapshot(
            count=self._count,
            mean_x=self._origin_x + self._mean_x,
            mean_y=self._origin_y + self._mean_y,
            co_moment=self._c_xy,
            covariance=cov,
            sample_covariance=sample_cov,
            correlation=corr,
            std_x=std_x,
            std_y=std_y,
        )


class LotMomentTracker:
    """Tracks 3-channel streaming moments and cross-channel covariances for a single lot."""

    def __init__(self, lot_id: str) -> None:
        self._lot_id = lot_id
        self._ir = StreamingMoment()
        self._ocv = StreamingMoment()
        self._cap = StreamingMoment()
        self._cov_ir_cap = StreamingCovariance()
        self._cov_ocv_cap = StreamingCovariance()

    @property
    def lot_id(self) -> str:
        return self._lot_id

    @property
    def count(self) -> int:
        return self._ir.count

    def update(self, ir_mohm: float, ocv_v: float, cap_ah: float) -> None:
        self._ir.update(ir_mohm)
        self._ocv.update(ocv_v)
        self._cap.update(cap_ah)
        self._cov_ir_cap.update(ir_mohm, cap_ah)
        self._cov_ocv_cap.update(ocv_v, cap_ah)

    def retract(self, ir_mohm: float, ocv_v: float, cap_ah: float) -> None:
        self._ir.retract(ir_mohm)
        self._ocv.retract(ocv_v)
        self._cap.retract(cap_ah)
        self._cov_ir_cap.retract(ir_mohm, cap_ah)
        self._cov_ocv_cap.retract(ocv_v, cap_ah)

    def merge(self, other: LotMomentTracker) -> LotMomentTracker:
        if self._lot_id != other._lot_id:
            raise ValueError(f"{MomentErrorCode.LOT_MISMATCH.value}: {self._lot_id} != {other._lot_id}")
        merged = LotMomentTracker(self._lot_id)
        merged._ir = self._ir.merge(other._ir)
        merged._ocv = self._ocv.merge(other._ocv)
        merged._cap = self._cap.merge(other._cap)
        merged._cov_ir_cap = self._cov_ir_cap.merge(other._cov_ir_cap)
        merged._cov_ocv_cap = self._cov_ocv_cap.merge(other._cov_ocv_cap)
        return merged

    def profile(self) -> CellMomentProfile:
        return CellMomentProfile(
            lot_id=self._lot_id,
            count=self.count,
            ir=self._ir.snapshot(),
            ocv=self._ocv.snapshot(),
            cap=self._cap.snapshot(),
            cov_ir_cap=self._cov_ir_cap.snapshot(),
            cov_ocv_cap=self._cov_ocv_cap.snapshot(),
        )
