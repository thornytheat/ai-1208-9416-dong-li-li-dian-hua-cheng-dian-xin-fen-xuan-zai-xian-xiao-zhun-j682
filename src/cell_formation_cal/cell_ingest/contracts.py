"""Data contracts for cell formation telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ChannelState(str, Enum):
    """Tri-state sensor reading classification."""

    VALID = "VALID"
    MISSING = "MISSING"
    SENSOR_FAULT = "SENSOR_FAULT"


class IngestStatus(str, Enum):
    """Outcome of ingesting a single raw cell telemetry record."""

    ACCEPTED = "ACCEPTED"
    LATE_ACCEPTED = "LATE_ACCEPTED"
    DUPLICATE = "DUPLICATE"
    DROPPED_TOO_LATE = "DROPPED_TOO_LATE"
    QUARANTINED = "QUARANTINED"
    EVICTED_OVERFLOW = "EVICTED_OVERFLOW"


class IngestErrorCode(str, Enum):
    """Typed diagnostic codes for telemetry ingestion failures."""

    INVALID_UNIT = "INGEST_INVALID_UNIT"
    MISSING_IDENTITY = "INGEST_MISSING_IDENTITY"
    MALFORMED_NUMBER = "INGEST_MALFORMED_NUMBER"
    NEGATIVE_PHYSICAL_VALUE = "INGEST_NEGATIVE_PHYSICAL_VALUE"
    SENTINEL_FAULT = "INGEST_SENTINEL_FAULT"
    WATERMARK_EXCEEDED = "INGEST_WATERMARK_EXCEEDED"
    BUFFER_OVERFLOW = "INGEST_BUFFER_OVERFLOW"


@dataclass(frozen=True)
class UnitSpec:
    """Unit normalization rules for a single physical measurement channel."""

    canonical_unit: str
    scale_factors: dict[str, float]
    allow_negative: bool = False
    offset_kelvin: bool = False


@dataclass(frozen=True)
class ChannelReading:
    """Normalized channel value paired with its quality state."""

    value: float | None
    state: ChannelState
    raw_unit: str
    canonical_unit: str
    error_code: IngestErrorCode | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "state": self.state.value,
            "raw_unit": self.raw_unit,
            "canonical_unit": self.canonical_unit,
            "error_code": self.error_code.value if self.error_code else None,
        }


@dataclass(frozen=True)
class CanonicalCellRecord:
    """Canonicalized telemetry record for a single formation cell."""

    cell_id: str
    lot_id: str
    line_id: str
    event_ts: float
    sequence_no: int
    ir_channel: ChannelReading
    ocv_channel: ChannelReading
    cap_channel: ChannelReading
    temp_channel: ChannelReading
    status: IngestStatus
    retracted: bool = False
    error_codes: tuple[IngestErrorCode, ...] = field(default_factory=tuple)

    @property
    def is_complete_valid(self) -> bool:
        return (
            self.ir_channel.state == ChannelState.VALID
            and self.ocv_channel.state == ChannelState.VALID
            and self.cap_channel.state == ChannelState.VALID
            and self.temp_channel.state == ChannelState.VALID
            and not self.retracted
        )

    @property
    def has_sensor_fault(self) -> bool:
        return any(
            ch.state == ChannelState.SENSOR_FAULT
            for ch in (self.ir_channel, self.ocv_channel, self.cap_channel, self.temp_channel)
        )

    @property
    def has_missing_channel(self) -> bool:
        return any(
            ch.state == ChannelState.MISSING
            for ch in (self.ir_channel, self.ocv_channel, self.cap_channel, self.temp_channel)
        )

    @property
    def ir_mohm(self) -> float | None:
        return self.ir_channel.value

    @property
    def ocv_v(self) -> float | None:
        return self.ocv_channel.value

    @property
    def cap_ah(self) -> float | None:
        return self.cap_channel.value

    @property
    def ambient_temp_c(self) -> float | None:
        return self.temp_channel.value

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "lot_id": self.lot_id,
            "line_id": self.line_id,
            "event_ts": self.event_ts,
            "sequence_no": self.sequence_no,
            "ir_mohm": self.ir_mohm,
            "ocv_v": self.ocv_v,
            "cap_ah": self.cap_ah,
            "ambient_temp_c": self.ambient_temp_c,
            "status": self.status.value,
            "retracted": self.retracted,
            "is_complete_valid": self.is_complete_valid,
            "error_codes": [code.value for code in self.error_codes],
        }


@dataclass(frozen=True)
class BufferPolicy:
    """Bounded memory and lateness policy for stream ingestion."""

    max_buffered_records: int = 4096
    max_lateness_seconds: float = 600.0
    dedup_window_size: int = 8192

    def __post_init__(self) -> None:
        if self.max_buffered_records < 1:
            raise ValueError("max_buffered_records must be >= 1")
        if self.max_lateness_seconds < 0.0:
            raise ValueError("max_lateness_seconds must be >= 0")
        if self.dedup_window_size < 1:
            raise ValueError("dedup_window_size must be >= 1")


@dataclass(frozen=True)
class IngestBatchSummary:
    """Aggregated outcome of ingesting a batch of raw telemetry payloads."""

    lot_id: str
    accepted: int
    late_accepted: int
    duplicates: int
    quarantined: int
    dropped_too_late: int
    evicted_overflow: int
    watermark_ts: float
    records: tuple[CanonicalCellRecord, ...]
