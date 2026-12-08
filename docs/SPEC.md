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

## Formation Rounds and Supplementary Reports

Telemetry may carry a round identifier (`round_id`, with aliases `round`, `formation_round_id`,
`round_no`, `round_code`, …) on each record or in the request envelope. A **round** is the
evidence scope for one formation pass of a lot: round-scoped moment accumulators, shrinkage
cohort profile, affine transforms, and drift assessment are all built only from that round's
current authoritative records. Records for two adjacent rounds never share calibration state.

- **Chunk invariance**: submitting one round as a single message or as arbitrary batches
  (including one record per call) settles the round deterministically from its complete
  current evidence set. Final per-cell grades, `grade_counts`, and batch yield
  (`yield_rate = (A+ + A) / total`, `usable_yield_rate` incl. `B`) are identical.
- **Early grading / release evidence**: every submission returns the current settled grade for
  its cells (`release_state=EARLY`). `POST .../rounds/<round_id>/finalize` (or `release`) marks
  the round `FINALIZED` and its revisions `RELEASED`; release always references same-round
  evidence by construction.
- **Supplements and revocation**: a late record for an existing `(lot, round, cell)` with new
  normalized evidence opens a new grade revision. If it conflicts with the released basis, the
  prior effective revision is marked `REVOKED` with
  `INVALIDATED_BY_CONFLICTING_SUPPLEMENT` (and the mirrored `decisions` row is invalidated with
  the same reason). `GET .../cells/<cell_id>/grade` always returns the newest effective grade;
  `.../history` returns every revision. A supplement arriving after finalization moves the round
  to `SUPPLEMENTED`.
- **Restart idempotency**: delivery keys (explicit `report_id`/`idempotency_key` when supplied,
  otherwise a content fingerprint over normalized evidence plus round scope) and the round
  ledger are durable in SQLite. On startup the service rebuilds round calibration counts from
  current ledger rows; retrying already-processed records replays zero calibration updates.
  The legacy telemetry path keeps a durable `telemetry_processed` ledger with the same guarantee.
- Mixed units are normalized to canonical units before round aggregation; sensor sentinels,
  missing channels, `NaN`/`Inf`, and extreme finite readings follow the same tri-state and
  numerical-stability rules as the base pipeline.

## HTTP API Endpoints

- `GET /healthz`: liveness check returning active baseline version and database readiness.
- `GET /routes`: route table listing available HTTP endpoints and methods.
- `POST /api/v1/lots/<lot_id>/telemetry`: ingest one or more cell telemetry records for a lot, run calibration/drift/grading, and return grading results plus drift status. Round-tagged payloads or `{"round_id": ..., "records": [...]}` envelopes are routed to round settlement.
- `GET /api/v1/lots/<lot_id>/grades`: list active grading decisions for `<lot_id>` (optional query parameter `include_invalidated=true`); response also includes per-round yield summaries.
- `GET /api/v1/lots/<lot_id>/drift`: retrieve latest sliding-window drift assessment and alert level for `<lot_id>`.
- `GET /api/v1/lots/<lot_id>/cells/<cell_id>/grade[?round_id=...]`: query the cell's current effective grade and revision history.
- `GET /api/v1/lots/<lot_id>/cells/<cell_id>/history[?round_id=...]`: list all grade revisions for a cell.
- `GET /api/v1/lots/<lot_id>/rounds`: list round summaries (status, grade counts, yield, calibration counts).
- `GET /api/v1/lots/<lot_id>/rounds/<round_id>` and `.../rounds/<round_id>/grades`: deterministic round summary / grade list.
- `POST /api/v1/lots/<lot_id>/rounds/<round_id>/telemetry` (aliases `/report`, `/ingest`, `/upload`): submit same-round readings in one or many batches.
- `POST /api/v1/lots/<lot_id>/rounds/<round_id>/supplements` (alias `/correction`): submit a late conflicting/correction report.
- `POST /api/v1/lots/<lot_id>/rounds/<round_id>/finalize` (aliases `/release`, `/close`): release the round against its complete same-round evidence.
- `POST /api/v1/lots/<lot_id>/rounds`: create/submit a round envelope `{"round_id": ..., "records": [...]}`.
- `POST /api/v1/lots/<lot_id>/supplements`: submit `{"round_id": ..., "records": [...]}` supplement envelope.
- `POST /api/v1/baselines`: publish a new baseline version (requires `expected_version`) or rollback (`{"action": "rollback", "target_version": 1}`).

## CLI Commands

- `demo`: executes a representative multi-line formation batch and prints JSON summary output.
- `bench`: executes a scaled workload (`--items`, default 1500) reporting throughput, P95 latency, and peak allocated memory.
- `fuzz`: executes invariance and resilience probes (`--seed`, `--rounds`) covering arrival-order permutations, scale/offset shifts, extreme inputs, and dead-sensor streams.
- `fault-replay`: executes the round supplement lifecycle probe (`--items`, `--seed`): whole/chunk parity, conflict revocation, and restart/retry calibration count idempotency, printing per-check pass flags.
- `serve`: starts the HTTP server (`--host`, `--port`, `--data-dir`).
