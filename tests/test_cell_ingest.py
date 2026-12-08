"""Unit tests for cell_ingest telemetry normalization, tri-state sentinels, and bounded buffering."""

from __future__ import annotations

import unittest

from cell_formation_cal.cell_ingest import (
    BufferPolicy,
    CellTelemetryIngestor,
    ChannelState,
    IngestErrorCode,
    IngestStatus,
    parse_channel_reading,
)


class TestCellIngest(unittest.TestCase):
    def test_unit_normalization_across_mohm_mv_mah_kelvin(self) -> None:
        ingestor = CellTelemetryIngestor()
        rec, evicted = ingestor.ingest_record(
            {
                "cell_id": "C-UNIT-1",
                "lot_id": "LOT-U",
                "line_id": "LINE-B",
                "event_ts": 100.0,
                "sequence_no": 1,
                "ir_value": 0.00025,
                "ir_unit": "Ohm",
                "ocv_value": 3295.0,
                "ocv_unit": "mV",
                "cap_value": 282500.0,
                "cap_unit": "mAh",
                "ambient_temp_c": 298.15,
                "temp_unit": "K",
            }
        )
        self.assertEqual(evicted, 0)
        self.assertTrue(rec.is_complete_valid)
        self.assertAlmostEqual(rec.ir_mohm or 0.0, 0.25, places=6)
        self.assertAlmostEqual(rec.ocv_v or 0.0, 3.295, places=6)
        self.assertAlmostEqual(rec.cap_ah or 0.0, 282.5, places=6)
        self.assertAlmostEqual(rec.ambient_temp_c or 0.0, 25.0, places=4)

    def test_tristate_distinguishes_missing_zero_and_sensor_fault(self) -> None:
        missing = parse_channel_reading("ir", None, "mOhm")
        missing_str = parse_channel_reading("ir", "N/A", "mOhm")
        valid_zero = parse_channel_reading("ir", 0.0, "mOhm")
        sentinel_fault = parse_channel_reading("ir", -9999.0, "mOhm")
        nan_fault = parse_channel_reading("ir", float("nan"), "mOhm")
        neg_fault = parse_channel_reading("ir", -0.5, "mOhm")

        self.assertEqual(missing.state, ChannelState.MISSING)
        self.assertIsNone(missing.value)
        self.assertEqual(missing_str.state, ChannelState.MISSING)
        self.assertEqual(valid_zero.state, ChannelState.VALID)
        self.assertEqual(valid_zero.value, 0.0)
        self.assertEqual(sentinel_fault.state, ChannelState.SENSOR_FAULT)
        self.assertEqual(sentinel_fault.error_code, IngestErrorCode.SENTINEL_FAULT)
        self.assertEqual(nan_fault.state, ChannelState.SENSOR_FAULT)
        self.assertEqual(neg_fault.state, ChannelState.SENSOR_FAULT)
        self.assertEqual(neg_fault.error_code, IngestErrorCode.NEGATIVE_PHYSICAL_VALUE)

    def test_out_of_order_late_within_window_and_too_late_drop(self) -> None:
        ingestor = CellTelemetryIngestor(BufferPolicy(max_buffered_records=32, max_lateness_seconds=60.0))
        r1, _ = ingestor.ingest_record(
            {"cell_id": "C1", "lot_id": "L1", "event_ts": 1000.0, "sequence_no": 1, "ir_value": 0.24, "ocv_value": 3.3, "cap_value": 282.0}
        )
        r2, _ = ingestor.ingest_record(
            {"cell_id": "C2", "lot_id": "L1", "event_ts": 960.0, "sequence_no": 2, "ir_value": 0.25, "ocv_value": 3.29, "cap_value": 281.0}
        )
        r3, _ = ingestor.ingest_record(
            {"cell_id": "C3", "lot_id": "L1", "event_ts": 900.0, "sequence_no": 3, "ir_value": 0.26, "ocv_value": 3.28, "cap_value": 280.0}
        )
        self.assertEqual(r1.status, IngestStatus.ACCEPTED)
        self.assertEqual(r2.status, IngestStatus.LATE_ACCEPTED)
        self.assertEqual(r3.status, IngestStatus.DROPPED_TOO_LATE)
        self.assertIn(IngestErrorCode.WATERMARK_EXCEEDED, r3.error_codes)

    def test_duplicate_record_detection(self) -> None:
        ingestor = CellTelemetryIngestor()
        payload = {"cell_id": "C-DUP", "lot_id": "L1", "event_ts": 500.0, "sequence_no": 7, "ir_value": 0.24, "ocv_value": 3.3, "cap_value": 282.0}
        first, _ = ingestor.ingest_record(payload)
        second, _ = ingestor.ingest_record(payload)
        self.assertEqual(first.status, IngestStatus.ACCEPTED)
        self.assertEqual(second.status, IngestStatus.DUPLICATE)

    def test_bounded_buffer_evicts_oldest_under_overflow(self) -> None:
        ingestor = CellTelemetryIngestor(BufferPolicy(max_buffered_records=5, dedup_window_size=64))
        batch = [
            {"cell_id": f"C-{i}", "lot_id": "L-OVF", "event_ts": 100.0 + i, "sequence_no": i + 1, "ir_value": 0.24, "ocv_value": 3.3, "cap_value": 282.0}
            for i in range(12)
        ]
        summary = ingestor.ingest_batch("L-OVF", batch)
        self.assertEqual(summary.accepted, 12)
        self.assertEqual(ingestor.total_buffered_records, 5)
        self.assertEqual(summary.evicted_overflow, 7)
        remaining = [r.cell_id for r in ingestor.list_lot_records("L-OVF")]
        self.assertEqual(remaining, ["C-7", "C-8", "C-9", "C-10", "C-11"])

    def test_invalid_unit_quarantines_record_with_typed_code(self) -> None:
        ingestor = CellTelemetryIngestor()
        rec, _ = ingestor.ingest_record(
            {"cell_id": "C-BADU", "lot_id": "L1", "event_ts": 200.0, "sequence_no": 1, "ir_value": 0.24, "ir_unit": "kOhm", "ocv_value": 3.3, "cap_value": 282.0}
        )
        self.assertEqual(rec.status, IngestStatus.QUARANTINED)
        self.assertFalse(rec.is_complete_valid)
        self.assertIn(IngestErrorCode.INVALID_UNIT, rec.error_codes)

    def test_retract_cell_marks_buffered_record_invalid_for_valid_only_query(self) -> None:
        ingestor = CellTelemetryIngestor()
        ingestor.ingest_record(
            {"cell_id": "C-RET", "lot_id": "L-R", "event_ts": 10.0, "sequence_no": 1, "ir_value": 0.24, "ocv_value": 3.3, "cap_value": 282.0}
        )
        prior = ingestor.retract_cell("L-R", "C-RET")
        self.assertIsNotNone(prior)
        self.assertEqual(len(ingestor.list_lot_records("L-R", valid_only=True)), 0)
        self.assertEqual(len(ingestor.list_lot_records("L-R", valid_only=False)), 1)
        self.assertIsNone(ingestor.retract_cell("L-R", "C-RET"))


if __name__ == "__main__":
    unittest.main()
