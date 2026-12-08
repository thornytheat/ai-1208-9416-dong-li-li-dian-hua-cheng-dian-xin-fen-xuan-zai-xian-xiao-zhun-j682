"""Behavioral regression tests for round-scoped supplementary reporting.

These tests encode the task contract:

* a cell's current effective grade is queryable after a supplement;
* same-round readings sent whole or split into arbitrary batches yield identical
  per-cell grades and batch yield;
* two rounds reporting concurrently stay evidence-isolated;
* a late conflicting record revokes the released original grade;
* restart + retry keeps calibration counts exactly once (no dup / no loss);
* mixed units and extreme readings obey the same invariants;
* the canonical high-load benchmark stays within generous pre-change bounds.
"""

from __future__ import annotations

import io
import json
import contextlib
import tempfile
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

from cell_formation_cal.cli import main as cli_main
from cell_formation_cal.cell_registry import run_pipeline_benchmark
from cell_formation_cal.round_ledger import RoundLedgerService
from cell_formation_cal.round_settlement import RoundSettlementService
from cell_formation_cal.round_supplement import RoundSupplementService
from cell_formation_cal.runtime import CellFormationRuntime
from cell_formation_cal.server import create_http_server


PATTERN_IR = lambda i: 0.242 + (i % 3) * 0.004  # noqa: E731
PATTERN_OCV = lambda i: 3.297 - (i % 3) * 0.002  # noqa: E731
PATTERN_CAP = lambda i: 283.2 - (i % 3) * 0.5  # noqa: E731


def build_round_records(
    n: int,
    *,
    prefix: str = "C",
    round_id: str = "R1",
    lot_id: str = "LOT-R",
    start_index: int = 0,
    mixed_units: bool = False,
    fault_indices: frozenset[int] | set[int] | None = None,
    extreme_indices: frozenset[int] | set[int] | None = None,
) -> list[dict]:
    """Build a deterministic nominal formation round with optional unit/extreme variants."""
    fault_indices = fault_indices or set()
    extreme_indices = extreme_indices or set()
    records: list[dict] = []
    for j in range(n):
        i = start_index + j
        ir = PATTERN_IR(i)
        ocv = PATTERN_OCV(i)
        cap = PATTERN_CAP(i)
        record: dict = {
            "cell_id": f"{prefix}-{i:03d}",
            "lot_id": lot_id,
            "line_id": "LINE-A",
            "event_ts": 1733640100.0 + i * 5.0,
            "sequence_no": i + 1,
            "ir_value": ir,
            "ir_unit": "mOhm",
            "ocv_value": ocv,
            "ocv_unit": "V",
            "cap_value": cap,
            "cap_unit": "Ah",
            "ambient_temp_c": 25.0 + (i % 4) * 0.2,
            "round_id": round_id,
        }
        if mixed_units:
            # Rotate explicit unit carriers; canonical normalized values stay identical.
            if j % 3 == 0:
                record["ir_value"] = ir / 1000.0
                record["ir_unit"] = "Ohm"
            if j % 4 == 0:
                record["ocv_value"] = ocv * 1000.0
                record["ocv_unit"] = "mV"
            if j % 5 == 0:
                record["cap_value"] = cap * 1000.0
                record["cap_unit"] = "mAh"
            if j % 2 == 0:
                record["line_id"] = "LINE-B"
        if j in fault_indices:
            record["ir_value"] = -9999.0
            record["ir_unit"] = "mOhm"
        if j in extreme_indices:
            record["ir_value"] = 1.0e9
            record["ir_unit"] = "mOhm"
            record["ocv_value"] = 1.0e6
            record["ocv_unit"] = "V"
            record["cap_value"] = 1.0e6
            record["cap_unit"] = "Ah"
        records.append(record)
    return records


def grade_map(summary: dict) -> dict[str, str]:
    return {g["cell_id"]: g["grade"] for g in summary["decisions"]}


class TestRoundSupplementContract(unittest.TestCase):
    def test_alias_modules_export_same_service(self) -> None:
        self.assertIs(RoundSettlementService, RoundSupplementService)
        self.assertIs(RoundLedgerService, RoundSupplementService)

    def test_whole_vs_chunked_grades_and_yield_are_identical(self) -> None:
        records = build_round_records(24)
        with tempfile.TemporaryDirectory() as root:
            # Reference: whole message in one submission.
            rt_whole = CellFormationRuntime(data_dir=f"{root}/whole")
            try:
                whole_result = rt_whole.submit_round_report("LOT-R", "R1", records)
                whole_summary = rt_whole.get_round_summary("LOT-R", "R1")
            finally:
                rt_whole.close()
            map_whole = grade_map(whole_summary)

            # Variant A: 4 batches of 6.
            rt_chunk = CellFormationRuntime(data_dir=f"{root}/chunk6")
            try:
                for offset in range(0, len(records), 6):
                    rt_chunk.submit_round_report("LOT-R", "R1", records[offset : offset + 6])
                chunk_summary = rt_chunk.get_round_summary("LOT-R", "R1")
            finally:
                rt_chunk.close()
            map_chunk = grade_map(chunk_summary)

            # Variant B: one record per batch (maximum fragmentation).
            rt_one = CellFormationRuntime(data_dir=f"{root}/chunk1")
            try:
                for record in records:
                    rt_one.submit_round_report("LOT-R", "R1", [record])
                one_summary = rt_one.get_round_summary("LOT-R", "R1")
            finally:
                rt_one.close()
            map_one = grade_map(one_summary)

        self.assertEqual(map_chunk, map_whole)
        self.assertEqual(map_one, map_whole)
        self.assertEqual(chunk_summary["grade_counts"], whole_summary["grade_counts"])
        self.assertEqual(one_summary["grade_counts"], whole_summary["grade_counts"])
        self.assertEqual(chunk_summary["yield_rate"], whole_summary["yield_rate"])
        self.assertEqual(chunk_summary["calibration_count"], 24)
        self.assertEqual(whole_result["round"]["yield"]["good_count"],
                         whole_summary["yield"]["good_count"])

    def test_existing_telemetry_endpoint_is_round_aware(self) -> None:
        records = build_round_records(18)
        with tempfile.TemporaryDirectory() as tmp:
            rt = CellFormationRuntime(data_dir=tmp)
            try:
                # Per-record round markers through the legacy facade, split in two calls.
                first = rt.ingest_telemetry("LOT-R", records[:9])
                second = rt.ingest_telemetry("LOT-R", records[9:])
                self.assertEqual(first["round_id"], "R1")
                self.assertEqual(second["round_id"], "R1")
                marker_map = grade_map(rt.get_round_summary("LOT-R", "R1"))

                # Envelope round id on records without markers.
                bare = [{k: v for k, v in r.items() if k != "round_id"} for r in records]
                env = rt.ingest_telemetry("LOT-ENV", bare, round_id="R-ENV")
                self.assertEqual(env["round_id"], "R-ENV")
                self.assertEqual(len(env["decisions"]), 18)
            finally:
                rt.close()

        # Independent whole reference for the marker round.
        with tempfile.TemporaryDirectory() as tmp:
            rt_ref = CellFormationRuntime(data_dir=tmp)
            try:
                rt_ref.submit_round_report("LOT-R", "R1", records)
                ref_map = grade_map(rt_ref.get_round_summary("LOT-R", "R1"))
            finally:
                rt_ref.close()
        self.assertEqual(marker_map, ref_map)

    def test_conflicting_late_supplement_revokes_original_grade(self) -> None:
        records = build_round_records(24)
        target = "C-000"
        with tempfile.TemporaryDirectory() as tmp:
            rt = CellFormationRuntime(data_dir=tmp)
            try:
                rt.submit_round_report("LOT-R", "R1", records)
                before_summary = rt.get_round_summary("LOT-R", "R1")
                before_map = grade_map(before_summary)
                before = rt.get_cell_effective_grade("LOT-R", target, round_id="R1")
                self.assertEqual(before["effective_grade"], "A+")
                rt.finalize_round("LOT-R", "R1")
                released = rt.get_cell_effective_grade("LOT-R", target, round_id="R1")
                self.assertTrue(released["released"])

                conflict = dict(records[0])
                conflict.update(
                    {
                        "ir_value": -9999.0,
                        "ir_unit": "mOhm",
                        "report_type": "supplement",
                        "event_ts": records[0]["event_ts"] + 1000.0,
                    }
                )
                result = rt.receive_supplement("LOT-R", [conflict], round_id="R1")
                self.assertEqual(result["round_status"], "SUPPLEMENTED")
                self.assertEqual(len(result["revoked"]), 1)
                revocation = result["revoked"][0]
                self.assertEqual(revocation["cell_id"], target)
                self.assertEqual(
                    revocation["reason"],
                    "INVALIDATED_BY_CONFLICTING_SUPPLEMENT",
                )
                self.assertEqual(revocation["old_grade"], "A+")

                after = rt.get_cell_effective_grade("LOT-R", target, round_id="R1")
                self.assertTrue(after["found"])
                self.assertEqual(after["effective_grade"], "HOLD")
                history = after["history"]
                self.assertGreaterEqual(len(history), 2)
                old_revision = [h for h in history if h["grade"] == "A+"][0]
                self.assertEqual(old_revision["lifecycle"], "REVOKED")
                self.assertIn(
                    "INVALIDATED_BY_CONFLICTING_SUPPLEMENT",
                    old_revision["reason_codes"],
                )

                summary = rt.get_round_summary("LOT-R", "R1")
                self.assertEqual(summary["grade_counts"]["A+"], 7)
                self.assertEqual(summary["grade_counts"]["HOLD"], 17)

                lot_grades = rt.get_lot_grades("LOT-R", include_invalidated=True)
                target_rows = [g for g in lot_grades["decisions"] if g["cell_id"] == target]
                active = [g for g in target_rows if not g["invalidated"]]
                invalid = [g for g in target_rows if g["invalidated"]]
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0]["grade"], "HOLD")
                self.assertEqual(active[0]["round_id"], "R1")
                self.assertTrue(any(
                    "INVALIDATED_BY_CONFLICTING_SUPPLEMENT" in g["reason_codes"]
                    for g in invalid
                ))

                # Other cells keep their grades; only the conflicted cell changes bin.
                after_map = grade_map(summary)
                unchanged = {cell: grade for cell, grade in before_map.items() if cell != target}
                after_unchanged = {cell: grade for cell, grade in after_map.items() if cell != target}
                self.assertEqual(after_unchanged, unchanged)
            finally:
                rt.close()

    def test_concurrent_two_rounds_keep_evidence_isolation(self) -> None:
        good = build_round_records(24, prefix="G", round_id="R-GOOD")
        bad = build_round_records(12, prefix="B", round_id="R-BAD", fault_indices={j for j in range(12)})
        with tempfile.TemporaryDirectory() as tmp:
            rt = CellFormationRuntime(data_dir=tmp)
            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def run_good() -> None:
                try:
                    barrier.wait(timeout=5)
                    rt.submit_round_report("LOT-C", "R-GOOD", good[:12])
                    rt.submit_round_report("LOT-C", "R-GOOD", good[12:])
                except BaseException as exc:  # pragma: no cover - reported via assertion
                    errors.append(exc)

            def run_bad() -> None:
                try:
                    barrier.wait(timeout=5)
                    rt.submit_round_report("LOT-C", "R-BAD", bad[:6])
                    rt.submit_round_report("LOT-C", "R-BAD", bad[6:])
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=run_good), threading.Thread(target=run_bad)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=15)
            self.assertEqual(errors, [])
            self.assertTrue(all(not t.is_alive() for t in threads))

            good_summary = rt.get_round_summary("LOT-C", "R-GOOD")
            bad_summary = rt.get_round_summary("LOT-C", "R-BAD")
            self.assertEqual(good_summary["total_cells"], 24)
            self.assertEqual(good_summary["calibration_count"], 24)
            self.assertEqual(bad_summary["total_cells"], 12)
            self.assertEqual(bad_summary["calibration_count"], 0)
            self.assertEqual(bad_summary["quarantined_cells"], 12)
            self.assertEqual(bad_summary["grade_counts"]["HOLD"], 12)

            good_ids = {g["cell_id"] for g in good_summary["decisions"]}
            bad_ids = {g["cell_id"] for g in bad_summary["decisions"]}
            self.assertEqual(good_ids, {f"G-{i:03d}" for i in range(24)})
            self.assertEqual(bad_ids, {f"B-{i:03d}" for i in range(12)})
            self.assertTrue(good_ids.isdisjoint(bad_ids))

            # Finalizing one round releases only its own same-round evidence.
            rt.finalize_round("LOT-C", "R-GOOD")
            good_after = rt.get_round_summary("LOT-C", "R-GOOD")
            bad_after = rt.get_round_summary("LOT-C", "R-BAD")
            self.assertTrue(all(g["released"] for g in good_after["decisions"]))
            self.assertTrue(all(g["release_state"] == "EARLY" for g in bad_after["decisions"]))
            rounds = rt.list_rounds("LOT-C")
            self.assertEqual({r["round_id"] for r in rounds}, {"R-GOOD", "R-BAD"})
            rt.close()

        # Sequential whole-round reference must match the concurrent settlement result.
        with tempfile.TemporaryDirectory() as tmp:
            rt_ref = CellFormationRuntime(data_dir=tmp)
            try:
                rt_ref.submit_round_report("LOT-C", "R-GOOD", good)
                ref_map = grade_map(rt_ref.get_round_summary("LOT-C", "R-GOOD"))
            finally:
                rt_ref.close()
        concurrent_map = grade_map(good_summary)
        self.assertEqual(concurrent_map, ref_map)

    def test_restart_retry_round_and_legacy_counts_are_exactly_once(self) -> None:
        records = build_round_records(12, mixed_units=True)
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = f"{tmp}/store"
            rt1 = CellFormationRuntime(data_dir=db_dir)
            try:
                rt1.submit_round_report("LOT-R", "R1", records)
                count_before = rt1.calibration_count("LOT-R", "R1")
                map_before = grade_map(rt1.get_round_summary("LOT-R", "R1"))
                grades_before = rt1.get_lot_grades("LOT-R")
                decisions_before = grades_before["total_returned"]
                counts_before = dict(grades_before["active_grade_counts"])
                self.assertEqual(count_before, 12)
            finally:
                rt1.close()

            rt2 = CellFormationRuntime(data_dir=db_dir)
            try:
                self.assertEqual(rt2.calibration_count("LOT-R", "R1"), 12)
                retry = rt2.submit_round_report("LOT-R", "R1", records)
                self.assertEqual(retry["replayed"], 12)
                self.assertEqual(retry["new_revisions"], 0)
                self.assertEqual(rt2.calibration_count("LOT-R", "R1"), 12)
                map_after = grade_map(rt2.get_round_summary("LOT-R", "R1"))
                self.assertEqual(map_after, map_before)
                # Round mirrors stay one active row per cell; no duplicate ledger rows.
                grades = rt2.get_lot_grades("LOT-R")
                self.assertEqual(grades["total_returned"], decisions_before)
                self.assertEqual(grades["active_grade_counts"], counts_before)
            finally:
                rt2.close()

        # Legacy telemetry path: persisted processed ledger rebuilds moments on restart.
        legacy = [
            {
                "cell_id": f"LEG-{i:03d}",
                "line_id": "LINE-A",
                "event_ts": 2000.0 + i * 3.0,
                "sequence_no": i + 1,
                "ir_value": PATTERN_IR(i),
                "ocv_value": PATTERN_OCV(i),
                "cap_value": PATTERN_CAP(i),
                "ambient_temp_c": 25.0,
            }
            for i in range(12)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rt1 = CellFormationRuntime(data_dir=tmp)
            try:
                rt1.ingest_telemetry("LLEG", legacy)
                self.assertEqual(rt1._lot_moments["LLEG"].count, 12)
            finally:
                rt1.close()
            rt2 = CellFormationRuntime(data_dir=tmp)
            try:
                self.assertEqual(rt2._lot_moments["LLEG"].count, 12)
                retry = rt2.ingest_telemetry("LLEG", legacy)
                self.assertEqual(rt2._lot_moments["LLEG"].count, 12)
                self.assertEqual(retry["ingest"]["replayed_after_restart"], 12)
                self.assertEqual(rt2.get_lot_grades("LLEG")["total_returned"], 12)
            finally:
                rt2.close()

    def test_mixed_units_and_extreme_readings_chunk_whole_parity(self) -> None:
        records = build_round_records(
            20,
            prefix="X",
            mixed_units=True,
            fault_indices={7},
            extreme_indices={3, 11},
        )
        with tempfile.TemporaryDirectory() as root:
            rt_whole = CellFormationRuntime(data_dir=f"{root}/w")
            try:
                rt_whole.submit_round_report("LOT-X", "RX", records)
                whole = rt_whole.get_round_summary("LOT-X", "RX")
            finally:
                rt_whole.close()
            rt_chunk = CellFormationRuntime(data_dir=f"{root}/c")
            try:
                for offset in range(0, len(records), 4):
                    rt_chunk.submit_round_report("LOT-X", "RX", records[offset : offset + 4])
                chunk = rt_chunk.get_round_summary("LOT-X", "RX")
            finally:
                rt_chunk.close()

        self.assertEqual(grade_map(chunk), grade_map(whole))
        self.assertEqual(chunk["grade_counts"], whole["grade_counts"])
        # One sentinel fault is quarantined; the two extreme-but-finite cells stay valid.
        self.assertEqual(whole["record_count"], 20)
        self.assertEqual(whole["quarantined_cells"], 1)
        self.assertEqual(whole["calibration_count"], 19)
        for grade in whole["grade_counts"]:
            self.assertIn(grade, {"A+", "A", "B", "HOLD", "SCRAP"})
        self.assertEqual(sum(whole["grade_counts"].values()), 20)

    def test_http_round_api_effective_grade_supplement_and_finalize(self) -> None:
        records = build_round_records(12, prefix="H", round_id="R-HTTP")
        with tempfile.TemporaryDirectory() as tmp:
            rt = CellFormationRuntime(data_dir=tmp)
            httpd = create_http_server("127.0.0.1", 0, runtime=rt)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"

            def request(method: str, path: str, payload: object | None = None):
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                req = urllib_request.Request(
                    base + path,
                    data=data,
                    headers={"Content-Type": "application/json"} if data else {},
                    method=method,
                )
                try:
                    with urllib_request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib_error.HTTPError as exc:
                    return exc.code, json.loads(exc.read().decode("utf-8"))

            try:
                status, routes = request("GET", "/routes")
                self.assertEqual(status, 200)
                paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/api/v1/lots/<lot_id>/cells/<cell_id>/grade", paths)
                self.assertIn("/api/v1/lots/<lot_id>/rounds/<round_id>/supplements", paths)

                status, posted = request(
                    "POST", "/api/v1/lots/LH/rounds/R-HTTP/telemetry", {"records": records}
                )
                self.assertEqual(status, 200)
                self.assertEqual(posted["round_id"], "R-HTTP")
                self.assertEqual(len(posted["decisions"]), 12)

                status, summary = request("GET", "/api/v1/lots/LH/rounds/R-HTTP")
                self.assertEqual(status, 200)
                self.assertEqual(summary["total_cells"], 12)

                target = "H-000"
                status, grade = request("GET", f"/api/v1/lots/LH/cells/{target}/grade?round_id=R-HTTP")
                self.assertEqual(status, 200)
                self.assertEqual(grade["cell_id"], target)
                self.assertIsNotNone(grade["effective_grade"])

                conflict = dict(records[0])
                conflict.update({"ir_value": -9999.0, "report_type": "supplement"})
                status, supp = request(
                    "POST", "/api/v1/lots/LH/rounds/R-HTTP/supplements", {"records": [conflict]}
                )
                self.assertEqual(status, 200)
                self.assertEqual(supp["revoked"][0]["reason"], "INVALIDATED_BY_CONFLICTING_SUPPLEMENT")

                status, grade2 = request("GET", f"/api/v1/lots/LH/cells/{target}/grade?round_id=R-HTTP")
                self.assertEqual(status, 200)
                self.assertEqual(grade2["effective_grade"], "HOLD")
                self.assertGreaterEqual(len(grade2["history"]), 2)

                status, finalized = request("POST", "/api/v1/lots/LH/rounds/R-HTTP/finalize", {})
                self.assertEqual(status, 200)
                self.assertEqual(finalized["status"], "FINALIZED")

                status, rounds = request("GET", "/api/v1/lots/LH/rounds")
                self.assertEqual(status, 200)
                self.assertEqual([r["round_id"] for r in rounds["rounds"]], ["R-HTTP"])

                # Bare-list supplement whose records carry the round marker is accepted too.
                bare_conflict = dict(records[1])
                bare_conflict["ir_value"] = -9999.0
                bare_conflict["report_type"] = "supplement"
                status, bare_supp = request(
                    "POST", "/api/v1/lots/LH/supplements", [bare_conflict]
                )
                self.assertEqual(status, 200, bare_supp)
                self.assertEqual(bare_supp["round_id"], "R-HTTP")
                self.assertTrue(bare_supp["revoked"])

                status, missing = request("GET", "/api/v1/lots/LH/cells/NOPE/grade")
                self.assertEqual(status, 404)
                self.assertFalse(missing["found"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt.close()

    def test_fault_replay_cli_reports_all_checks_passing(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "12", "--seed", "7"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["all_passed"], report["checks"])
        self.assertEqual(report["calibration_count"], 12)

    def test_high_load_benchmark_stays_within_bounds(self) -> None:
        metrics = run_pipeline_benchmark(items=1500, batch_size=50, seed=42)
        self.assertEqual(metrics.items, 1500)
        self.assertEqual(metrics.decisions_recorded, 1500)
        self.assertEqual(metrics.journal_mode, "wal")
        self.assertGreater(metrics.throughput_per_sec, 0.0)
        # Generous regression guard around the pre-change ~1.1s / ~2.7MB baseline.
        self.assertLess(metrics.elapsed_ms, 20000.0)
        self.assertLess(metrics.peak_memory_bytes, 30_000_000)


if __name__ == "__main__":
    unittest.main()
