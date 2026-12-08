# Interface & Data Contract Specification

## Canonical Measurement Units

All telemetry ingested into `cell_ingest` is normalized into canonical plant units before downstream statistical aggregation:

- Internal resistance: `mOhm` (accepts `mOhm`, `Ohm`)
- Open-circuit voltage: `V` (accepts `V`, `mV`)
- Capacity: `Ah` (accepts `Ah`, `mAh`)
- Ambient temperature: `C` (accepts `C`, `K`)

## Telemetry Quality States

Each numeric channel is tagged with an explicit quality state:

- `VALID`: finite physical measurement within sensor bounds (including genuine zero readings where applicable).
- `MISSING`: absent field (`null` / empty string / omitted).
- `SENSOR_FAULT`: tester fault sentinel (such as `-9999`, `99999`, `NaN`, `Inf`, or physically invalid negative resistance/capacity).

Faulty and missing channels are quarantined from moment accumulation and flagged to the grading arbiter instead of being coerced to zero.

## Grading Outcomes

- `A+`: high-margin cell meeting primary capacity, OCV, and resistance targets with high calibration confidence.
- `A`: standard automotive-grade cell meeting baseline acceptance criteria.
- `B`: secondary energy-storage grade cell within usable tolerance.
- `HOLD`: quarantined for re-test due to missing/faulty telemetry, OOD flag, stale baseline mismatch, or severe lot drift affecting borderline cells.
- `SCRAP`: cell outside physical recovery limits.

## HTTP API Endpoints

- `GET /healthz`: liveness check returning active baseline version and database readiness.
- `GET /routes`: route table listing available HTTP endpoints and methods.
- `POST /api/v1/lots/<lot_id>/telemetry`: ingest one or more cell telemetry records for a lot, run calibration/drift/grading, and return grading results plus drift status.
- `GET /api/v1/lots/<lot_id>/grades`: list active grading decisions for `<lot_id>` (optional query parameter `include_invalidated=true`).
- `GET /api/v1/lots/<lot_id>/drift`: retrieve latest sliding-window drift assessment and alert level for `<lot_id>`.
- `POST /api/v1/baselines`: publish a new baseline version (requires `expected_version`) or rollback (`{"action": "rollback", "target_version": 1}`).

## CLI Commands

- `demo`: executes a representative multi-line formation batch and prints JSON summary output.
- `bench`: executes a scaled workload (`--items`, default 1500) reporting throughput, P95 latency, and peak allocated memory.
- `fuzz`: executes invariance and resilience probes (`--seed`, `--rounds`) covering arrival-order permutations, scale/offset shifts, extreme inputs, and dead-sensor streams.
- `serve`: starts the HTTP server (`--host`, `--port`, `--data-dir`).
