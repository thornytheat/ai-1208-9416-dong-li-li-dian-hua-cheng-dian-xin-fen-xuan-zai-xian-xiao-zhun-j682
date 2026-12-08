"""Cell formation telemetry ingestion, unit normalization, and bounded buffering."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import hashlib
import json
import math
from typing import Any

from .contracts import (
    BufferPolicy,
    CanonicalCellRecord,
    ChannelReading,
    ChannelState,
    IngestBatchSummary,
    IngestErrorCode,
    IngestStatus,
    UnitSpec,
)

UNIT_SPECS: dict[str, UnitSpec] = {
    "ir": UnitSpec(
        canonical_unit="mOhm",
        scale_factors={"mohm": 1.0, "ohm": 1000.0},
        allow_negative=False,
    ),
    "ocv": UnitSpec(
        canonical_unit="V",
        scale_factors={"v": 1.0, "mv": 0.001},
        allow_negative=False,
    ),
    "cap": UnitSpec(
        canonical_unit="Ah",
        scale_factors={"ah": 1.0, "mah": 0.001},
        allow_negative=False,
    ),
    "temp": UnitSpec(
        canonical_unit="C",
        scale_factors={"c": 1.0, "k": 1.0},
        allow_negative=True,
        offset_kelvin=True,
    ),
}

FAULT_SENTINELS: frozenset[float] = frozenset({-9999.0, -999.0, 99999.0, 999999.0})
MISSING_STRINGS: frozenset[str] = frozenset({"", "na", "n/a", "null", "none", "-"})
FAULT_STRINGS: frozenset[str] = frozenset({"err", "error", "fault", "open", "short", "nan", "inf", "-inf"})


def convert_to_canonical_unit(channel_name: str, value: float, raw_unit: str) -> tuple[float | None, IngestErrorCode | None]:
    """Convert a finite numeric reading to its canonical plant unit."""
    spec = UNIT_SPECS[channel_name]
    normalized_unit = raw_unit.strip().lower()
    if normalized_unit not in spec.scale_factors:
        return None, IngestErrorCode.INVALID_UNIT
    if spec.offset_kelvin and normalized_unit == "k":
        converted = value - 273.15
    else:
        converted = value * spec.scale_factors[normalized_unit]
    if not math.isfinite(converted):
        return None, IngestErrorCode.MALFORMED_NUMBER
    if not spec.allow_negative and converted < 0.0:
        return None, IngestErrorCode.NEGATIVE_PHYSICAL_VALUE
    return converted, None


def parse_channel_reading(channel_name: str, raw_value: Any, raw_unit: str | None) -> ChannelReading:
    """Parse a raw measurement into VALID, MISSING, or SENSOR_FAULT without coercing nulls to zero."""
    spec = UNIT_SPECS[channel_name]
    unit_str = (raw_unit if raw_unit is not None else spec.canonical_unit).strip() or spec.canonical_unit

    if raw_value is None:
        return ChannelReading(
            value=None,
            state=ChannelState.MISSING,
            raw_unit=unit_str,
            canonical_unit=spec.canonical_unit,
        )

    if isinstance(raw_value, bool):
        return ChannelReading(
            value=None,
            state=ChannelState.SENSOR_FAULT,
            raw_unit=unit_str,
            canonical_unit=spec.canonical_unit,
            error_code=IngestErrorCode.MALFORMED_NUMBER,
        )

    if isinstance(raw_value, str):
        token = raw_value.strip()
        lowered = token.lower()
        if lowered in MISSING_STRINGS:
            return ChannelReading(
                value=None,
                state=ChannelState.MISSING,
                raw_unit=unit_str,
                canonical_unit=spec.canonical_unit,
            )
        if lowered in FAULT_STRINGS:
            return ChannelReading(
                value=None,
                state=ChannelState.SENSOR_FAULT,
                raw_unit=unit_str,
                canonical_unit=spec.canonical_unit,
                error_code=IngestErrorCode.SENTINEL_FAULT,
            )
        try:
            numeric = float(token)
        except ValueError:
            return ChannelReading(
                value=None,
                state=ChannelState.SENSOR_FAULT,
                raw_unit=unit_str,
                canonical_unit=spec.canonical_unit,
                error_code=IngestErrorCode.MALFORMED_NUMBER,
            )
    else:
        try:
            numeric = float(raw_value)
        except (TypeError, ValueError):
            return ChannelReading(
                value=None,
                state=ChannelState.SENSOR_FAULT,
                raw_unit=unit_str,
                canonical_unit=spec.canonical_unit,
                error_code=IngestErrorCode.MALFORMED_NUMBER,
            )

    if not math.isfinite(numeric):
        return ChannelReading(
            value=None,
            state=ChannelState.SENSOR_FAULT,
            raw_unit=unit_str,
            canonical_unit=spec.canonical_unit,
            error_code=IngestErrorCode.SENTINEL_FAULT,
        )

    if numeric in FAULT_SENTINELS:
        return ChannelReading(
            value=None,
            state=ChannelState.SENSOR_FAULT,
            raw_unit=unit_str,
            canonical_unit=spec.canonical_unit,
            error_code=IngestErrorCode.SENTINEL_FAULT,
        )

    converted, err = convert_to_canonical_unit(channel_name, numeric, unit_str)
    if err is not None:
        return ChannelReading(
            value=None,
            state=ChannelState.SENSOR_FAULT,
            raw_unit=unit_str,
            canonical_unit=spec.canonical_unit,
            error_code=err,
        )

    return ChannelReading(
        value=converted,
        state=ChannelState.VALID,
        raw_unit=unit_str,
        canonical_unit=spec.canonical_unit,
    )


def canonical_record_to_dict(record: CanonicalCellRecord) -> dict[str, Any]:
    """Serialize a canonical record into a JSON-safe, reconstruction-friendly dict."""
    channels = {
        "ir": record.ir_channel,
        "ocv": record.ocv_channel,
        "cap": record.cap_channel,
        "temp": record.temp_channel,
    }
    return {
        "cell_id": record.cell_id,
        "lot_id": record.lot_id,
        "line_id": record.line_id,
        "event_ts": record.event_ts,
        "sequence_no": record.sequence_no,
        "status": record.status.value,
        "retracted": record.retracted,
        "error_codes": [code.value for code in record.error_codes],
        "channels": [
            {
                "name": name,
                "value": ch.value,
                "state": ch.state.value,
                "raw_unit": ch.raw_unit,
                "canonical_unit": ch.canonical_unit,
                "error_code": ch.error_code.value if ch.error_code is not None else None,
            }
            for name, ch in channels.items()
        ],
    }


def canonical_record_from_dict(data: dict[str, Any]) -> CanonicalCellRecord:
    """Rebuild a CanonicalCellRecord from :func:`canonical_record_to_dict` output."""
    channel_by_name: dict[str, ChannelReading] = {}
    for chd in data.get("channels", []):
        error_value = chd.get("error_code")
        channel_by_name[str(chd["name"])] = ChannelReading(
            value=chd.get("value"),
            state=ChannelState(str(chd["state"])),
            raw_unit=str(chd.get("raw_unit", "")),
            canonical_unit=str(chd.get("canonical_unit", "")),
            error_code=IngestErrorCode(error_value) if error_value else None,
        )
    return CanonicalCellRecord(
        cell_id=str(data["cell_id"]),
        lot_id=str(data["lot_id"]),
        line_id=str(data.get("line_id", "LINE-A")),
        event_ts=float(data.get("event_ts", 0.0)),
        sequence_no=int(data.get("sequence_no", 0)),
        ir_channel=channel_by_name["ir"],
        ocv_channel=channel_by_name["ocv"],
        cap_channel=channel_by_name["cap"],
        temp_channel=channel_by_name["temp"],
        status=IngestStatus(str(data.get("status", IngestStatus.ACCEPTED.value))),
        retracted=bool(data.get("retracted", False)),
        error_codes=tuple(IngestErrorCode(code) for code in data.get("error_codes", [])),
    )


def canonical_record_fingerprint(record: CanonicalCellRecord) -> str:
    """Stable content hash over normalized evidence; identical retries hash alike."""
    payload = canonical_record_to_dict(record)
    # Status/retraction are processing state, not measurement evidence; keep the
    # fingerprint focused on identity + normalized channel evidence.
    payload.pop("status", None)
    payload.pop("retracted", None)
    payload.pop("error_codes", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CellTelemetryIngestor:
    """Stateful bounded ingestor handling out-of-order, late, duplicate, and faulty cell streams."""

    def __init__(
        self,
        policy: BufferPolicy | None = None,
        line_default_units: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self._policy = policy or BufferPolicy()
        self._line_default_units = line_default_units or {}
        self._watermarks: dict[str, float] = {}
        self._dedup_keys: OrderedDict[tuple[str, str, int], float] = OrderedDict()
        self._buffers: dict[str, OrderedDict[str, CanonicalCellRecord]] = {}
        self._eviction_count: int = 0

    @property
    def policy(self) -> BufferPolicy:
        return self._policy

    @property
    def total_buffered_records(self) -> int:
        return sum(len(lot_buf) for lot_buf in self._buffers.values())

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    def get_watermark(self, lot_id: str) -> float:
        return self._watermarks.get(lot_id, 0.0)

    def _resolve_unit(self, line_id: str, raw: dict[str, Any], field_key: str, default_key: str, fallback: str) -> str:
        explicit = raw.get(field_key)
        if explicit is not None and str(explicit).strip():
            return str(explicit).strip()
        line_cfg = self._line_default_units.get(line_id, {})
        return str(line_cfg.get(default_key, fallback))

    def _evict_if_needed(self) -> int:
        evicted = 0
        while self.total_buffered_records >= self._policy.max_buffered_records:
            oldest_lot: str | None = None
            oldest_cell: str | None = None
            oldest_ts = float("inf")
            for lot_id, lot_buf in self._buffers.items():
                if not lot_buf:
                    continue
                first_cell_id, first_rec = next(iter(lot_buf.items()))
                if first_rec.event_ts < oldest_ts:
                    oldest_ts = first_rec.event_ts
                    oldest_lot = lot_id
                    oldest_cell = first_cell_id
            if oldest_lot is None or oldest_cell is None:
                break
            self._buffers[oldest_lot].pop(oldest_cell, None)
            if not self._buffers[oldest_lot]:
                self._buffers.pop(oldest_lot, None)
            evicted += 1
            self._eviction_count += 1
        return evicted

    def _remember_dedup(self, key: tuple[str, str, int], event_ts: float) -> bool:
        if key in self._dedup_keys:
            self._dedup_keys.move_to_end(key)
            return True
        self._dedup_keys[key] = event_ts
        while len(self._dedup_keys) > self._policy.dedup_window_size:
            self._dedup_keys.popitem(last=False)
        return False

    def parse_record(self, raw: dict[str, Any], default_lot_id: str | None = None) -> CanonicalCellRecord:
        """Parse one raw payload into a canonical record without dedup/watermark/buffer side effects.

        The round/supplement settlement engine uses this so corrected re-reports sharing a
        cell/sequence identity are parsed as new evidence revisions instead of being swallowed
        by the streaming ingestor's process-local duplicate window.
        """
        cell_id = str(raw.get("cell_id") or "").strip()
        lot_id = str(raw.get("lot_id") or default_lot_id or "").strip()
        line_id = str(raw.get("line_id") or "LINE-A").strip() or "LINE-A"

        try:
            event_ts = float(raw.get("event_ts", 0.0))
        except (TypeError, ValueError):
            event_ts = float("nan")
        try:
            sequence_no = int(raw.get("sequence_no", 0))
        except (TypeError, ValueError):
            sequence_no = -1

        ir_unit = self._resolve_unit(line_id, raw, "ir_unit", "default_ir_unit", "mOhm")
        ocv_unit = self._resolve_unit(line_id, raw, "ocv_unit", "default_ocv_unit", "V")
        cap_unit = self._resolve_unit(line_id, raw, "cap_unit", "default_cap_unit", "Ah")
        temp_unit = self._resolve_unit(line_id, raw, "temp_unit", "default_temp_unit", "C")

        ir_ch = parse_channel_reading("ir", raw.get("ir_value"), ir_unit)
        ocv_ch = parse_channel_reading("ocv", raw.get("ocv_value"), ocv_unit)
        cap_ch = parse_channel_reading("cap", raw.get("cap_value"), cap_unit)
        temp_raw = raw.get("ambient_temp_c", 25.0)
        temp_ch = parse_channel_reading("temp", temp_raw, temp_unit)

        errors: list[IngestErrorCode] = []
        for ch in (ir_ch, ocv_ch, cap_ch, temp_ch):
            if ch.error_code is not None:
                errors.append(ch.error_code)

        identity_invalid = not cell_id or not lot_id or not math.isfinite(event_ts) or sequence_no < 0
        if identity_invalid:
            errors.append(IngestErrorCode.MISSING_IDENTITY)
            return CanonicalCellRecord(
                cell_id=cell_id or "UNKNOWN",
                lot_id=lot_id or "UNKNOWN",
                line_id=line_id,
                event_ts=0.0 if not math.isfinite(event_ts) else event_ts,
                sequence_no=max(sequence_no, 0),
                ir_channel=ir_ch,
                ocv_channel=ocv_ch,
                cap_channel=cap_ch,
                temp_channel=temp_ch,
                status=IngestStatus.QUARANTINED,
                error_codes=tuple(errors),
            )

        status = (
            IngestStatus.QUARANTINED
            if any(ch.state != ChannelState.VALID for ch in (ir_ch, ocv_ch, cap_ch, temp_ch))
            else IngestStatus.ACCEPTED
        )
        return CanonicalCellRecord(
            cell_id=cell_id,
            lot_id=lot_id,
            line_id=line_id,
            event_ts=event_ts,
            sequence_no=sequence_no,
            ir_channel=ir_ch,
            ocv_channel=ocv_ch,
            cap_channel=cap_ch,
            temp_channel=temp_ch,
            status=status,
            error_codes=tuple(errors),
        )

    def ingest_record(self, raw: dict[str, Any], default_lot_id: str | None = None) -> tuple[CanonicalCellRecord, int]:
        """Ingest one raw payload, returning the canonical record and count of overflow evictions."""
        parsed = self.parse_record(raw, default_lot_id=default_lot_id)
        if IngestErrorCode.MISSING_IDENTITY in parsed.error_codes:
            return parsed, 0

        cell_id = parsed.cell_id
        lot_id = parsed.lot_id
        event_ts = parsed.event_ts
        sequence_no = parsed.sequence_no

        dedup_key = (lot_id, cell_id, sequence_no)
        if self._remember_dedup(dedup_key, event_ts):
            return replace(parsed, status=IngestStatus.DUPLICATE), 0

        current_wm = self._watermarks.get(lot_id)
        if current_wm is None:
            self._watermarks[lot_id] = event_ts
            status = IngestStatus.ACCEPTED
        elif event_ts >= current_wm:
            self._watermarks[lot_id] = event_ts
            status = IngestStatus.ACCEPTED
        elif current_wm - event_ts <= self._policy.max_lateness_seconds:
            status = IngestStatus.LATE_ACCEPTED
        else:
            return replace(
                parsed,
                status=IngestStatus.DROPPED_TOO_LATE,
                error_codes=parsed.error_codes + (IngestErrorCode.WATERMARK_EXCEEDED,),
            ), 0

        if any(
            ch.state != ChannelState.VALID
            for ch in (parsed.ir_channel, parsed.ocv_channel, parsed.cap_channel, parsed.temp_channel)
        ):
            status = IngestStatus.QUARANTINED

        evicted = self._evict_if_needed()
        rec = replace(parsed, status=status)
        lot_buf = self._buffers.setdefault(lot_id, OrderedDict())
        lot_buf[cell_id] = rec
        lot_buf.move_to_end(cell_id)
        return rec, evicted

    def ingest_batch(self, lot_id: str, raw_records: list[dict[str, Any]]) -> IngestBatchSummary:
        """Ingest a list of raw payloads for a lot and return structured summary."""
        accepted = 0
        late_accepted = 0
        duplicates = 0
        quarantined = 0
        dropped_too_late = 0
        evicted_total = 0
        out: list[CanonicalCellRecord] = []

        for raw in raw_records:
            rec, evicted = self.ingest_record(raw, default_lot_id=lot_id)
            evicted_total += evicted
            out.append(rec)
            if rec.status == IngestStatus.ACCEPTED:
                accepted += 1
            elif rec.status == IngestStatus.LATE_ACCEPTED:
                late_accepted += 1
            elif rec.status == IngestStatus.DUPLICATE:
                duplicates += 1
            elif rec.status == IngestStatus.QUARANTINED:
                quarantined += 1
            elif rec.status == IngestStatus.DROPPED_TOO_LATE:
                dropped_too_late += 1

        return IngestBatchSummary(
            lot_id=lot_id,
            accepted=accepted,
            late_accepted=late_accepted,
            duplicates=duplicates,
            quarantined=quarantined,
            dropped_too_late=dropped_too_late,
            evicted_overflow=evicted_total,
            watermark_ts=self.get_watermark(lot_id),
            records=tuple(out),
        )

    def retract_cell(self, lot_id: str, cell_id: str) -> CanonicalCellRecord | None:
        """Mark a buffered cell record as retracted and return the prior record."""
        lot_buf = self._buffers.get(lot_id)
        if not lot_buf or cell_id not in lot_buf:
            return None
        prior = lot_buf[cell_id]
        if prior.retracted:
            return None
        retracted = CanonicalCellRecord(
            cell_id=prior.cell_id,
            lot_id=prior.lot_id,
            line_id=prior.line_id,
            event_ts=prior.event_ts,
            sequence_no=prior.sequence_no,
            ir_channel=prior.ir_channel,
            ocv_channel=prior.ocv_channel,
            cap_channel=prior.cap_channel,
            temp_channel=prior.temp_channel,
            status=prior.status,
            retracted=True,
            error_codes=prior.error_codes,
        )
        lot_buf[cell_id] = retracted
        return prior

    def list_lot_records(self, lot_id: str, valid_only: bool = False) -> list[CanonicalCellRecord]:
        """Return buffered lot records sorted deterministically by (event_ts, sequence_no, cell_id)."""
        lot_buf = self._buffers.get(lot_id)
        if not lot_buf:
            return []
        records = [r for r in lot_buf.values() if not valid_only or r.is_complete_valid]
        records.sort(key=lambda r: (r.event_ts, r.sequence_no, r.cell_id))
        return records
