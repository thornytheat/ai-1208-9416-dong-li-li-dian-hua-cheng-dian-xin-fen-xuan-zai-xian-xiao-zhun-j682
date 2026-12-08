> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cell-formation-cal

Online calibration and scale-shift resilient cell grading service for power lithium-ion battery formation lines.

## Scope

Power battery formation and grading stations emit continuous cell measurements for internal resistance (`mOhm`/`Ohm`), open-circuit voltage (`V`/`mV`), and discharge capacity (`Ah`/`mAh`). Shop-floor telemetry arrives across multiple parallel formation cabinets with mixed physical units, cabinet ambient temperature drift, out-of-order or delayed tester uploads, sensor fault sentinels, and newly ramped small lots.

`cell-formation-cal` ingests these telemetry streams, maintains streaming lot statistics, applies per-line thermal/scale calibration, stabilizes sparse lots against plant priors, evaluates calibrated grading probabilities and lot-level drift alerts, and persists version-bound grading decisions (`A+`, `A`, `B`, `HOLD`, `SCRAP`) in SQLite WAL storage.

## Module Layout

- `src/cell_formation_cal/cell_ingest`: Telemetry parsing, unit normalization, tri-state sensor quality tagging, bounded watermark buffering, deduplication, and late-record handling.
- `src/cell_formation_cal/welford_moments`: Single-pass streaming moment estimator supporting parallel batch merging and sample retraction.
- `src/cell_formation_cal/scale_bridge`: Per-line unit guard and temperature/scale normalization bound to active baseline versions.
- `src/cell_formation_cal/cohort_shrink`: Low-sample lot parameter stabilization toward plant priors for newly started lines.
- `src/cell_formation_cal/grade_calibrator`: Numerically stable grade probability scoring, confidence estimation, and out-of-distribution detection.
- `src/cell_formation_cal/lot_drift`: Sliding-window lot distribution shift monitor emitting graded drift alerts.
- `src/cell_formation_cal/binning_arbiter`: Idempotent cell grade decision engine balancing lot drift holdback and high-margin cell retention.
- `src/cell_formation_cal/round_supplement`: Round-scoped supplementary report ledger with chunk-invariant deterministic settlement, per-cell effective grade queries, conflict-driven grade revocation, concurrent round isolation, and restart-rebuildable calibration counts (plus `round_settlement`/`round_ledger`/`supplement` compatibility modules and the `fault-replay` CLI probe).
- `src/cell_formation_cal/cell_registry`: SQLite WAL baseline/decision store with optimistic version locking, rollback invalidation, round ledger/revision tables, durable processed-telemetry ledger, benchmark runner, and stress check suite.

## Quick Start

Run tests with Python 3.11 standard library only:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run CLI commands:

```bash
PYTHONPATH=src python3 -m cell_formation_cal.cli demo
PYTHONPATH=src python3 -m cell_formation_cal.cli bench --items 1500
PYTHONPATH=src python3 -m cell_formation_cal.cli fuzz --seed 42
PYTHONPATH=src python3 -m cell_formation_cal.cli fault-replay --items 24
PYTHONPATH=src python3 -m cell_formation_cal.cli serve --host 0.0.0.0 --port 8000
```

Run via Docker Compose (host port `18315` -> container port `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18315/healthz
curl -fsS http://127.0.0.1:18315/routes
```
