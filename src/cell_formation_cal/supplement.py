"""Compatibility alias module for :mod:`cell_formation_cal.round_supplement`."""

from .round_supplement import *  # noqa: F401,F403
from .round_supplement import (  # noqa: F401
    GradeLifecycle,
    ReleaseState,
    RoundGradeView,
    RoundStatus,
    RoundSubmissionResult,
    RevokedGrade,
    RoundSupplementService,
    build_yield,
    detect_finalize_flag,
    detect_round_id,
    detect_supplement,
    empty_grade_counts,
    normalize_round_id,
)

SupplementService = RoundSupplementService
SupplementManager = RoundSupplementService
RoundCoordinator = RoundSupplementService
RoundManager = RoundSupplementService
