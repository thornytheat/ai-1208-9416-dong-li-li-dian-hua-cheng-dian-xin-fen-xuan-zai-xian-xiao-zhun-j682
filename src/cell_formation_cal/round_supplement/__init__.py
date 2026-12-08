"""Round-scoped supplementary reporting and effective grade settlement package."""

from .contracts import (
    GRADE_BINS,
    GOOD_GRADES,
    USABLE_GRADES,
    GradeLifecycle,
    ReleaseState,
    RoundGradeView,
    RoundStatus,
    RoundSubmissionResult,
    RevokedGrade,
    build_yield,
    empty_grade_counts,
)
from .service import (
    RoundSupplementService,
    detect_finalize_flag,
    detect_round_id,
    detect_supplement,
    normalize_round_id,
)

# Descriptive aliases for callers that prefer the settlement/ledger vocabulary.
RoundSettlementService = RoundSupplementService
RoundLedgerService = RoundSupplementService
RoundReportService = RoundSupplementService
RoundCoordinator = RoundSupplementService
RoundManager = RoundSupplementService
SupplementService = RoundSupplementService
SupplementManager = RoundSupplementService
RoundLedger = RoundSupplementService

__all__ = [
    "GRADE_BINS",
    "GOOD_GRADES",
    "USABLE_GRADES",
    "GradeLifecycle",
    "ReleaseState",
    "RoundGradeView",
    "RoundStatus",
    "RoundSubmissionResult",
    "RevokedGrade",
    "RoundSupplementService",
    "RoundSettlementService",
    "RoundLedgerService",
    "RoundReportService",
    "RoundCoordinator",
    "RoundManager",
    "SupplementService",
    "SupplementManager",
    "RoundLedger",
    "build_yield",
    "empty_grade_counts",
    "detect_finalize_flag",
    "detect_round_id",
    "detect_supplement",
    "normalize_round_id",
]
