"""Unit tests for scale_bridge affine invariance, thermal compensation, and unit guards."""

from __future__ import annotations

import unittest

from cell_formation_cal.cell_ingest import (
    CanonicalCellRecord,
    CellTelemetryIngestor,
    ChannelReading,
    ChannelState,
    IngestStatus,
)
from cell_formation_cal.scale_bridge import (
    LineThermalProfile,
    ScaleBridgeService,
    ScaleErrorCode,
    standardize_affine_series,
)


class TestScaleBridge(unittest.TestCase):
    def _make_records(self, scale: float = 1.0, shift: float = 0.0, temp: float = 25.0) -> list[CanonicalCellRecord]:
        ingestor = CellTelemetryIngestor()
        base_vals = [
            (0.230, 3.302, 284.5),
            (0.240, 3.298, 283.2),
            (0.248, 3.295, 282.4),
            (0.255, 3.291, 281.1),
            (0.264, 3.286, 279.8),
        ]
        payloads = []
        for idx, (ir, ocv, cap) in enumerate(base_vals):
            payloads.append(
                {
                    "cell_id": f"C-{idx}",
                    "lot_id": "LOT-AFF",
                    "line_id": "LINE-A",
                    "event_ts": 100.0 + idx,
                    "sequence_no": idx + 1,
                    "ir_value": ir * scale + shift,
                    "ir_unit": "mOhm",
                    "ocv_value": ocv * scale + shift,
                    "ocv_unit": "V",
                    "cap_value": cap * scale + shift,
                    "cap_unit": "Ah",
                    "ambient_temp_c": temp,
                }
            )
        return list(ingestor.ingest_batch("LOT-AFF", payloads).records)

    def test_standardize_affine_series_invariant_to_positive_scale_and_shift(self) -> None:
        xs = [0.22, 0.24, 0.25, 0.26, 0.29, 0.31]
        z_base, _ = standardize_affine_series(xs)
        z_transformed, _ = standardize_affine_series([17.5 * x + 4200.0 for x in xs])
        for a, b in zip(z_base, z_transformed):
            self.assertAlmostEqual(a, b, places=10)

    def test_batch_affine_normalization_preserves_z_vectors_under_scale_and_offset(self) -> None:
        bridge = ScaleBridgeService(baseline_version=1)
        recs_base = self._make_records(scale=1.0, shift=0.0, temp=25.0)
        recs_shifted = self._make_records(scale=3.5, shift=12.0, temp=25.0)

        feats_base = bridge.normalize_batch_affine(recs_base, expected_baseline_version=1)
        feats_shifted = bridge.normalize_batch_affine(recs_shifted, expected_baseline_version=1)
        self.assertEqual(len(feats_base), len(feats_shifted))
        for fa, fb in zip(feats_base, feats_shifted):
            self.assertAlmostEqual(fa.z_ir, fb.z_ir, places=9)
            self.assertAlmostEqual(fa.z_ocv, fb.z_ocv, places=9)
            self.assertAlmostEqual(fa.z_cap, fb.z_cap, places=9)
            self.assertAlmostEqual(fa.bridged_cap_ah, fb.bridged_cap_ah, places=8)

    def test_thermal_compensation_adjusts_measurements_to_reference_temperature(self) -> None:
        profile = LineThermalProfile(
            line_id="LINE-HOT",
            temp_ref_c=25.0,
            ir_temp_coeff=0.002,
            ocv_temp_coeff=-0.001,
            cap_temp_coeff=0.1,
        )
        bridge = ScaleBridgeService(baseline_version=1, line_profiles={"LINE-HOT": profile})
        ingestor = CellTelemetryIngestor()
        rec, _ = ingestor.ingest_record(
            {
                "cell_id": "H-1",
                "lot_id": "L-H",
                "line_id": "LINE-HOT",
                "event_ts": 10.0,
                "sequence_no": 1,
                "ir_value": 0.265,
                "ocv_value": 3.285,
                "cap_value": 283.5,
                "ambient_temp_c": 35.0,
            }
        )
        ir_c, ocv_c, cap_c = bridge.apply_thermal_compensation(rec)
        self.assertAlmostEqual(ir_c, 0.245, places=6)
        self.assertAlmostEqual(ocv_c, 3.295, places=6)
        self.assertAlmostEqual(cap_c, 282.5, places=6)

    def test_cross_line_unit_mixing_is_rejected(self) -> None:
        bridge = ScaleBridgeService(baseline_version=1)
        bad_record = CanonicalCellRecord(
            cell_id="MIX-1",
            lot_id="L-MIX",
            line_id="LINE-A",
            event_ts=1.0,
            sequence_no=1,
            ir_channel=ChannelReading(0.00024, ChannelState.VALID, "Ohm", "Ohm"),
            ocv_channel=ChannelReading(3.29, ChannelState.VALID, "V", "V"),
            cap_channel=ChannelReading(282.0, ChannelState.VALID, "Ah", "Ah"),
            temp_channel=ChannelReading(25.0, ChannelState.VALID, "C", "C"),
            status=IngestStatus.ACCEPTED,
        )
        with self.assertRaises(ValueError) as ctx:
            bridge.apply_thermal_compensation(bad_record)
        self.assertIn(ScaleErrorCode.UNIT_MIXING_DETECTED.value, str(ctx.exception))

    def test_baseline_version_mismatch_raises_typed_error(self) -> None:
        bridge = ScaleBridgeService(baseline_version=2)
        recs = self._make_records()
        with self.assertRaises(ValueError) as ctx:
            bridge.normalize_batch_affine(recs, expected_baseline_version=1)
        self.assertIn(ScaleErrorCode.BASELINE_VERSION_MISMATCH.value, str(ctx.exception))

    def test_degenerate_constant_lot_normalizes_without_nan(self) -> None:
        ingestor = CellTelemetryIngestor()
        recs = list(
            ingestor.ingest_batch(
                "LOT-C",
                [
                    {"cell_id": f"C-{i}", "lot_id": "LOT-C", "line_id": "LINE-A", "event_ts": float(i), "sequence_no": i + 1, "ir_value": 0.245, "ocv_value": 3.295, "cap_value": 282.5}
                    for i in range(6)
                ],
            ).records
        )
        bridge = ScaleBridgeService(baseline_version=1)
        feats = bridge.normalize_batch_affine(recs, expected_baseline_version=1)
        self.assertEqual(len(feats), 6)
        for feat in feats:
            self.assertEqual(feat.z_ir, 0.0)
            self.assertEqual(feat.z_ocv, 0.0)
            self.assertEqual(feat.z_cap, 0.0)
            self.assertEqual(set(feat.degenerate_channels), {"ir", "ocv", "cap"})

    def test_bind_baseline_rejects_non_positive_reference_std(self) -> None:
        bridge = ScaleBridgeService(baseline_version=1)
        with self.assertRaises(ValueError) as ctx:
            bridge.bind_baseline(2, (0.245, 3.295, 282.5), (0.0, 0.012, 2.4))
        self.assertIn(ScaleErrorCode.INVALID_SCALE_FACTOR.value, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
