"""Restart/retry replay compatibility entry point.

The durable round ledger plus the processed-telemetry ledger make retried deliveries
idempotent; the CLI ``fault-replay`` probe exercises the same path end to end.
"""

from .cli import run_fault_replay_probe as run_fault_replay  # noqa: F401
from .round_supplement import (  # noqa: F401
    RoundSupplementService,
    detect_round_id,
    detect_supplement,
)

__all__ = ["run_fault_replay", "RoundSupplementService", "detect_round_id", "detect_supplement"]
