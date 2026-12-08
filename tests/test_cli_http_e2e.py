"""End-to-end tests for runtime version propagation, CLI commands, and live HTTP server."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

from cell_formation_cal.cli import main as cli_main
from cell_formation_cal.runtime import CellFormationRuntime
from cell_formation_cal.server import create_http_server


class TestCliHttpEndToEnd(unittest.TestCase):
    def _http_json(
        self,
        base_url: str,
        method: str,
        path: str,
        payload: object | None = None,
    ) -> tuple[int, dict[str, object]]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib_request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib_request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_runtime_baseline_publish_rollback_and_retraction_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt = CellFormationRuntime(data_dir=tmpdir)
            try:
                batch_v1 = [
                    {
                        "cell_id": "E2E-1",
                        "lot_id": "LOT-E2E",
                        "line_id": "LINE-A",
                        "event_ts": 1000.0,
                        "sequence_no": 1,
                        "ir_value": 0.240,
                        "ocv_value": 3.299,
                        "cap_value": 284.0,
                        "ambient_temp_c": 25.0,
                    },
                    {
                        "cell_id": "E2E-2",
                        "lot_id": "LOT-E2E",
                        "line_id": "LINE-B",
                        "event_ts": 1005.0,
                        "sequence_no": 2,
                        "ir_value": 0.000246,
                        "ir_unit": "Ohm",
                        "ocv_value": 3295.0,
                        "ocv_unit": "mV",
                        "cap_value": 282500.0,
                        "cap_unit": "mAh",
                        "ambient_temp_c": 26.0,
                    },
                ]
                r1 = rt.ingest_telemetry("LOT-E2E", batch_v1)
                self.assertEqual(r1["baseline_version"], 1)
                self.assertEqual(len(r1["decisions"]), 2)

                v2 = rt.publish_baseline("cal-v2", {"temperature": 1.05}, expected_version=1)
                self.assertEqual(v2["version"], 2)

                r2 = rt.ingest_telemetry(
                    "LOT-E2E",
                    [
                        {
                            "cell_id": "E2E-3",
                            "lot_id": "LOT-E2E",
                            "line_id": "LINE-A",
                            "event_ts": 1010.0,
                            "sequence_no": 3,
                            "ir_value": 0.242,
                            "ocv_value": 3.297,
                            "cap_value": 283.5,
                        }
                    ],
                )
                self.assertEqual(r2["baseline_version"], 2)

                rb = rt.rollback_baseline(1)
                self.assertEqual(rb["active_version"], 1)
                self.assertEqual(rb["invalidated_decisions"], 1)

                active_after_rb = rt.get_lot_grades("LOT-E2E", include_invalidated=False)
                self.assertEqual(active_after_rb["total_returned"], 2)

                retract = rt.retract_late_sample("LOT-E2E", "E2E-1")
                self.assertTrue(retract["retracted"])
                self.assertEqual(retract["invalidated_decisions"], 2)
            finally:
                rt.close()

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["demo"], "cell_formation_cal")
        self.assertEqual(parsed["rollback"]["active_version"], 1)

    def test_cli_bench_outputs_latency_and_memory_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "150", "--batch-size", "30"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["items"], 150)
        self.assertGreater(parsed["peak_memory_bytes"], 0)
        self.assertGreater(parsed["throughput_per_sec"], 0.0)

    def test_cli_fuzz_outputs_passing_invariance_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fuzz", "--seed", "77", "--rounds", "8"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])

    def test_http_healthz_and_routes_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt = CellFormationRuntime(data_dir=tmpdir)
            httpd = create_http_server("127.0.0.1", 0, runtime=rt)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                status, health = self._http_json(base_url, "GET", "/healthz")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["journal_mode"], "wal")

                status, routes = self._http_json(base_url, "GET", "/routes")
                self.assertEqual(status, 200)
                paths = [r["path"] for r in routes["routes"]]
                self.assertIn("/api/v1/lots/<lot_id>/telemetry", paths)
                self.assertIn("/api/v1/baselines", paths)
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt.close()

    def test_http_telemetry_grades_and_drift_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt = CellFormationRuntime(data_dir=tmpdir)
            httpd = create_http_server("127.0.0.1", 0, runtime=rt)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                records = [
                    {
                        "cell_id": f"H-{i}",
                        "line_id": "LINE-A",
                        "event_ts": 2000.0 + i,
                        "sequence_no": i + 1,
                        "ir_value": 0.242 + (i % 3) * 0.004,
                        "ocv_value": 3.297 - (i % 3) * 0.002,
                        "cap_value": 283.2 - (i % 3) * 0.5,
                    }
                    for i in range(8)
                ]
                status, ingest_resp = self._http_json(
                    base_url, "POST", "/api/v1/lots/LOT-HTTP/telemetry", {"records": records}
                )
                self.assertEqual(status, 200)
                self.assertEqual(len(ingest_resp["decisions"]), 8)

                status, grades_resp = self._http_json(base_url, "GET", "/api/v1/lots/LOT-HTTP/grades")
                self.assertEqual(status, 200)
                self.assertEqual(grades_resp["total_returned"], 8)

                status, drift_resp = self._http_json(base_url, "GET", "/api/v1/lots/LOT-HTTP/drift")
                self.assertEqual(status, 200)
                self.assertEqual(drift_resp["lot_id"], "LOT-HTTP")
                self.assertEqual(drift_resp["window_count"], 8)
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt.close()

    def test_http_baselines_publish_conflict_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt = CellFormationRuntime(data_dir=tmpdir)
            httpd = create_http_server("127.0.0.1", 0, runtime=rt)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                status, created = self._http_json(
                    base_url,
                    "POST",
                    "/api/v1/baselines",
                    {"name": "http-v2", "expected_version": 1, "payload": {"temperature": 1.05}},
                )
                self.assertEqual(status, 201)
                self.assertEqual(created["version"], 2)

                status, conflict = self._http_json(
                    base_url,
                    "POST",
                    "/api/v1/baselines",
                    {"name": "stale-v2", "expected_version": 1, "payload": {}},
                )
                self.assertEqual(status, 409)
                self.assertEqual(conflict["actual_version"], 2)

                status, rb = self._http_json(
                    base_url,
                    "POST",
                    "/api/v1/baselines",
                    {"action": "rollback", "target_version": 1},
                )
                self.assertEqual(status, 200)
                self.assertEqual(rb["active_version"], 1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt.close()


if __name__ == "__main__":
    unittest.main()
