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
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/telemetry", "description": "Ingest and grade lot cell telemetry (round_id/supplement markers route to round settlement)"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/grades", "description": "List grading decisions for a lot"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/drift", "description": "Fetch latest lot drift assessment"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/cells/<cell_id>/grade", "description": "Query the cell's current effective grade after supplements and revocations"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/cells/<cell_id>/history", "description": "List all grade revisions for a cell"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/rounds", "description": "List formation rounds and their yield summaries"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/rounds/<round_id>", "description": "Fetch one round's deterministic grades and batch yield"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/rounds/<round_id>/grades", "description": "List effective grades for one round"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/rounds/<round_id>/telemetry", "description": "Submit same-round readings in one or many batches; grades/yield are chunk-invariant"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/rounds/<round_id>/supplements", "description": "Submit a late supplementary/correction report for a round; conflicts revoke prior grades"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/rounds/<round_id>/finalize", "description": "Finalize/release a round against its complete same-round evidence"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/supplements", "description": "Submit a supplement envelope {'round_id': ..., 'records': [...]} for a lot"},
    {"method": "POST", "path": "/api/v1/baselines", "description": "Publish a new baseline version or rollback"},
]


class CellFormationHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared CellFormationRuntime instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: CellFormationRuntime) -> None:
        self.runtime = runtime
        super().__init__(server_address, CellFormationRequestHandler)


def _envelope_flag(envelope: dict[str, Any], fields: tuple[str, ...]) -> bool:
    """Read a boolean-ish finalization flag from a request envelope."""
    for field in fields:
        value = envelope.get(field)
        if isinstance(value, bool):
            if value:
                return True
        elif value is not None and str(value).strip().lower() in ("1", "true", "yes", "y", "on"):
            return True
    return False


def _resolve_round_id(envelope: dict[str, Any], records: list[dict[str, Any]]) -> str | None:
    """Resolve the round from an envelope field or a common per-record marker."""
    from .round_supplement import detect_round_id, normalize_round_id

    explicit = (
        envelope.get("round_id")
        or envelope.get("round")
        or envelope.get("formation_round_id")
    )
    rid = normalize_round_id(explicit) if explicit is not None else None
    if rid:
        return rid
    markers = {detect_round_id(r) for r in records if isinstance(r, dict)}
    markers.discard(None)
    if len(markers) == 1:
        return next(iter(markers))
    return None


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

    @staticmethod
    def _records_and_envelope(body: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Normalize a telemetry body into ``(records, envelope)``.

        Accepts a bare JSON list, ``{"records": [...]}``, or a round envelope carrying
        ``round_id`` / finalization flags alongside the records.
        """
        if isinstance(body, list):
            return [r for r in body if isinstance(r, dict)], {}
        if isinstance(body, dict):
            records = body.get("records")
            if isinstance(records, list):
                return [r for r in records if isinstance(r, dict)], body
            # Some round endpoints may receive a single record object.
            if body.get("cell_id") is not None:
                return [body], body
        raise ValueError("Expected JSON list or {'records': [...]}")

    def _send_error(self, status: HTTPStatus, error: str, detail: str | None = None) -> None:
        payload: dict[str, object] = {"error": error}
        if detail:
            payload["detail"] = detail
        self._send_json(status, payload)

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
        # /api/v1/lots/<lot_id>/...
        if len(parts) >= 5 and parts[0] == "api" and parts[1] == "v1" and parts[2] == "lots":
            lot_id = parts[3]
            tail = parts[4:]

            if tail == ["grades"]:
                include_inv = query.get("include_invalidated", ["false"])[0].lower() in ("1", "true", "yes")
                result = self.server.runtime.get_lot_grades(lot_id, include_invalidated=include_inv)
                self._send_json(HTTPStatus.OK, result)
                return

            if tail == ["drift"]:
                result = self.server.runtime.get_lot_drift(lot_id)
                self._send_json(HTTPStatus.OK, result)
                return

            if tail == ["rounds"]:
                result = {"lot_id": lot_id, "rounds": self.server.runtime.list_rounds(lot_id)}
                self._send_json(HTTPStatus.OK, result)
                return

            # /rounds/<round_id> and /rounds/<round_id>/grades
            if len(tail) in (2, 3) and tail[0] == "rounds":
                round_id = tail[1]
                try:
                    summary = self.server.runtime.get_round_summary(lot_id, round_id)
                except KeyError as exc:
                    self._send_error(HTTPStatus.NOT_FOUND, "ROUND_NOT_FOUND", str(exc))
                    return
                if len(tail) == 3 and tail[2] == "grades":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "lot_id": lot_id,
                            "round_id": round_id,
                            "total_returned": len(summary["decisions"]),
                            "active_grade_counts": summary["grade_counts"],
                            "yield": summary["yield"],
                            "decisions": summary["decisions"],
                        },
                    )
                    return
                if len(tail) == 2:
                    self._send_json(HTTPStatus.OK, summary)
                    return

            # /cells/<cell_id> (current effective grade without explicit resource suffix)
            if len(tail) == 2 and tail[0] == "cells":
                cell_id = tail[1]
                round_id = query.get("round_id", [None])[0] or query.get("round", [None])[0]
                result = self.server.runtime.get_cell_effective_grade(lot_id, cell_id, round_id=round_id)
                status = HTTPStatus.OK if result.get("found", True) else HTTPStatus.NOT_FOUND
                self._send_json(status, result)
                return

            # /cells/<cell_id>/grade and /cells/<cell_id>/history
            if len(tail) == 3 and tail[0] == "cells" and tail[2] in ("grade", "effective-grade"):
                cell_id = tail[1]
                round_id = query.get("round_id", [None])[0] or query.get("round", [None])[0]
                result = self.server.runtime.get_cell_effective_grade(lot_id, cell_id, round_id=round_id)
                status = HTTPStatus.OK if result.get("found", True) else HTTPStatus.NOT_FOUND
                self._send_json(status, result)
                return

            if len(tail) == 3 and tail[0] == "cells" and tail[2] == "history":
                cell_id = tail[1]
                round_id = query.get("round_id", [None])[0]
                current = self.server.runtime.get_cell_effective_grade(lot_id, cell_id, round_id=round_id)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "lot_id": lot_id,
                        "cell_id": cell_id,
                        "effective_grade": current.get("effective_grade"),
                        "history": current.get("history", []),
                    },
                )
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

        if (
            len(parts) == 5
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "lots"
            and parts[4] == "telemetry"
        ):
            lot_id = parts[3]
            try:
                records, envelope = self._records_and_envelope(body)
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", str(exc))
                return
            round_id = _resolve_round_id(envelope, records)
            finalize = _envelope_flag(envelope, ("final", "finalize", "is_final", "complete", "round_complete", "release"))
            try:
                result = self.server.runtime.ingest_telemetry(
                    lot_id, records, round_id=round_id, finalize=finalize
                )
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "VALIDATION_ERROR", str(exc))
                return
            self._send_json(HTTPStatus.OK, result)
            return

        # /api/v1/lots/<lot_id>/rounds  (create/submit a round envelope)
        if (
            len(parts) == 5
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "lots"
            and parts[4] == "rounds"
        ):
            lot_id = parts[3]
            try:
                records, envelope = self._records_and_envelope(body)
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", str(exc))
                return
            round_id = _resolve_round_id(envelope, records)
            if not round_id:
                self._send_error(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", "round_id is required")
                return
            finalize = _envelope_flag(envelope, ("final", "finalize", "is_final", "complete", "round_complete", "release"))
            try:
                result = self.server.runtime.submit_round_report(
                    lot_id, str(round_id), records, finalize=finalize,
                    report_kind="supplement" if _envelope_flag(
                        envelope, ("is_supplement", "supplement", "is_correction")
                    ) else "telemetry",
                )
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "VALIDATION_ERROR", str(exc))
                return
            self._send_json(HTTPStatus.OK, result)
            return

        # /api/v1/lots/<lot_id>/supplements  (envelope with round_id + records)
        if (
            len(parts) == 5
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "lots"
            and parts[4] == "supplements"
        ):
            lot_id = parts[3]
            try:
                records, envelope = self._records_and_envelope(body)
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", str(exc))
                return
            round_id = _resolve_round_id(envelope, records)
            finalize = _envelope_flag(envelope, ("final", "finalize", "is_final", "complete", "round_complete", "release"))
            try:
                result = self.server.runtime.receive_supplement(
                    lot_id, records, round_id=round_id, finalize=finalize
                )
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, "VALIDATION_ERROR", str(exc))
                return
            self._send_json(HTTPStatus.OK, result)
            return

        # /api/v1/lots/<lot_id>/rounds/<round_id>/{telemetry,supplements,finalize,release}
        if (
            len(parts) == 7
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "lots"
            and parts[4] == "rounds"
        ):
            lot_id = parts[3]
            round_id = parts[5]
            action = parts[6]
            if action in ("telemetry", "supplements", "report", "ingest", "upload", "correction"):
                try:
                    records, envelope = self._records_and_envelope(body)
                except ValueError as exc:
                    self._send_error(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", str(exc))
                    return
                finalize = _envelope_flag(envelope, ("final", "finalize", "is_final", "complete", "round_complete", "release"))
                try:
                    result = self.server.runtime.submit_round_report(
                        lot_id,
                        round_id,
                        records,
                        finalize=finalize,
                        report_kind="supplement" if action in ("supplements", "correction") else "telemetry",
                    )
                except ValueError as exc:
                    self._send_error(HTTPStatus.BAD_REQUEST, "VALIDATION_ERROR", str(exc))
                    return
                self._send_json(HTTPStatus.OK, result)
                return
            if action in ("finalize", "release", "close"):
                try:
                    result = self.server.runtime.finalize_round(lot_id, round_id)
                except KeyError as exc:
                    self._send_error(HTTPStatus.NOT_FOUND, "ROUND_NOT_FOUND", str(exc))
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
