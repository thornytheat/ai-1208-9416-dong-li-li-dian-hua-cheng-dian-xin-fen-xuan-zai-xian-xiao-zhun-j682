"""Standard-library ThreadingHTTPServer API for cell formation calibration."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .cell_registry import BaselineVersionConflictError
from .runtime import CellFormationRuntime

API_ROUTES: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP routes"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/telemetry", "description": "Ingest and grade lot cell telemetry"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/grades", "description": "List grading decisions for a lot"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/drift", "description": "Fetch latest lot drift assessment"},
    {"method": "POST", "path": "/api/v1/baselines", "description": "Publish a new baseline version or rollback"},
]


class CellFormationHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared CellFormationRuntime instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: CellFormationRuntime) -> None:
        self.runtime = runtime
        super().__init__(server_address, CellFormationRequestHandler)


class CellFormationRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for cell formation telemetry and calibration endpoints."""

    server: CellFormationHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Any:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 10 * 1024 * 1024:
            raise ValueError("Request body size out of bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.runtime.health_status())
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": API_ROUTES})
            return

        parts = [seg for seg in path.split("/") if seg]
        if len(parts) == 5 and parts[0] == "api" and parts[1] == "v1" and parts[2] == "lots":
            lot_id = parts[3]
            resource = parts[4]
            if resource == "grades":
                include_inv = query.get("include_invalidated", ["false"])[0].lower() in ("1", "true", "yes")
                result = self.server.runtime.get_lot_grades(lot_id, include_invalidated=include_inv)
                self._send_json(HTTPStatus.OK, result)
                return
            if resource == "drift":
                result = self.server.runtime.get_lot_drift(lot_id)
                self._send_json(HTTPStatus.OK, result)
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        parts = [seg for seg in path.split("/") if seg]

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})
            return

        if len(parts) == 5 and parts[0] == "api" and parts[1] == "v1" and parts[2] == "lots" and parts[4] == "telemetry":
            lot_id = parts[3]
            if isinstance(body, list):
                records = body
            elif isinstance(body, dict) and isinstance(body.get("records"), list):
                records = body["records"]
            else:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "BAD_REQUEST", "detail": "Expected JSON list or {'records': [...]}"},
                )
                return
            try:
                result = self.server.runtime.ingest_telemetry(lot_id, records)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "VALIDATION_ERROR", "detail": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/api/v1/baselines":
            if not isinstance(body, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": "Expected JSON object"})
                return
            action = str(body.get("action", "publish")).strip().lower()
            if action == "rollback":
                if "target_version" not in body:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": "target_version required"})
                    return
                try:
                    target_version = int(body["target_version"])
                    result = self.server.runtime.rollback_baseline(target_version)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "BASELINE_NOT_FOUND", "detail": str(exc)})
                    return
                except (TypeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if "expected_version" not in body or "name" not in body:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "BAD_REQUEST", "detail": "name and expected_version are required"},
                )
                return
            try:
                result = self.server.runtime.publish_baseline(
                    name=str(body["name"]),
                    payload=dict(body.get("payload") or {}),
                    expected_version=int(body["expected_version"]),
                    notes=str(body.get("notes", "")),
                )
            except BaselineVersionConflictError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": exc.error_code.value,
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                )
                return
            except (TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})
                return
            self._send_json(HTTPStatus.CREATED, result)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    runtime: CellFormationRuntime | None = None,
) -> CellFormationHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    rt = runtime or CellFormationRuntime()
    return CellFormationHTTPServer((host, port), rt)
