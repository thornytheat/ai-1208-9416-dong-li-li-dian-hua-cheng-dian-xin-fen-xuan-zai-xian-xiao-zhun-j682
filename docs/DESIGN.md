# Architecture & Engineering Design

## System Overview

`cell_formation_cal` processes cell formation test streams from power lithium-ion battery production lines and outputs deterministic, version-tracked grading decisions (`A+`, `A`, `B`, `HOLD`, `SCRAP`). The runtime is structured into eight independent domain packages orchestrated by `runtime.py` and exposed over both CLI (`cli.py`) and HTTP (`server.py`).

## Dependency Flow

The package graph is strictly acyclic:

1. `cell_ingest` and `welford_moments` form the base data ingestion and streaming statistics layer with zero cross-package imports.
2. `scale_bridge` depends on `cell_ingest` and `welford_moments` to convert validated measurements into line-aligned reference features.
3. `cohort_shrink` depends on `welford_moments` to stabilize early-lot summaries when only a few cells have completed formation.
4. `grade_calibrator` depends on `scale_bridge` and `cohort_shrink` to produce calibrated class probabilities and OOD flags.
5. `lot_drift` depends on `welford_moments` and `scale_bridge` to monitor sliding-window shifts relative to the active baseline.
6. `binning_arbiter` depends on `cell_ingest`, `grade_calibrator`, and `lot_drift` to issue idempotent cell bin decisions.
7. `cell_registry` persists versioned baselines, grading ledgers, and rollback state in SQLite WAL mode.

## Baseline Version Propagation

Calibration baselines carry a monotonically increasing integer `version` stored in `cell_registry`:

- Publishing a new baseline requires providing the current `expected_version` so concurrent line updates cannot overwrite each other silently.
- Upon publish or rollback, `runtime.py` synchronizes the active `baseline_version` across `scale_bridge`, `grade_calibrator`, `lot_drift`, and `binning_arbiter`.
- Every grading decision persisted to `cell_registry` records the `baseline_version` under which it was evaluated.
- Rolling back a baseline or retracting a late faulty record invalidates affected lot decisions in both `binning_arbiter` and `cell_registry` so downstream MES consumers never mix grades computed under conflicting baselines.

## Storage & Concurrency

SQLite operates in WAL mode (`PRAGMA journal_mode=WAL`) under `APP_DATA_DIR` (defaulting to `/tmp/cell_formation_cal_data`). Writes serialize cleanly via connection transactions and an internal mutex, keeping HTTP endpoints safe under concurrent requests in `ThreadingHTTPServer`.

## Round-Scoped Supplement Settlement

The `round_supplement` package adds a durable round ledger (`round_meta`, `round_ledger`, `round_grade_revisions`, `round_calibration_counts`) alongside the versioned `decisions` ledger (round mirrors carry `round_id`/`round_revision`/`grade_state`). Each `(lot_id, round_id)` owns independent Welford moment accumulators, shrinkage profile, affine transforms, and a one-shot round drift assessment, so grades are a deterministic function of the round's current authoritative evidence and are identical whether the round arrives whole or in chunks. Delivery keys are content fingerprints (or explicit client idempotency keys); retries after restart rebuild calibration state from `round_ledger` and apply zero duplicate counts. A conflicting late reading inserts a new grade revision, revokes the prior effective revision and its `decisions` mirror with `INVALIDATED_BY_CONFLICTING_SUPPLEMENT`, and the cell effective-grade query resolves the newest active revision. The legacy ingestion path additionally records `telemetry_processed` so restart retries cannot double-count lot moments or drift windows. All round settlements commit their ledger, revisions, mirrors, and audit events in a single transaction per submission.
