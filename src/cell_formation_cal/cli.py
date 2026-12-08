"""Command-line interface for demo, bench, fuzz, fault-replay, and HTTP server modes."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile

from .cell_registry import run_invariance_fuzz_suite, run_pipeline_benchmark
from .runtime import CellFormationRuntime
from .server import create_http_server


def build_replay_records(items: int, seed: int = 42) -> list[dict]:
    """Build a deterministic mixed-unit nominal round for the fault-replay probe."""
    rng = random.Random(seed)
    records: list[dict] = []
    for i in range(items):
        ir = 0.242 + (i % 3) * 0.004 + rng.uniform(-0.001, 0.001)
        ocv = 3.297 - (i % 3) * 0.002 + rng.uniform(-0.0005, 0.0005)
        cap = 283.2 - (i % 3) * 0.5 + rng.uniform(-0.2, 0.2)
        record: dict = {
            "cell_id": f"REPLAY-{i:04d}",
            "lot_id": "LOT-REPLAY",
            "line_id": "LINE-B" if i % 2 else "LINE-A",
            "event_ts": 1733640100.0 + i * 5.0,
            "sequence_no": i + 1,
            "ir_value": ir,
            "ir_unit": "mOhm",
            "ocv_value": ocv,
            "ocv_unit": "V",
            "cap_value": cap,
            "cap_unit": "Ah",
            "ambient_temp_c": 25.0 + (i % 4) * 0.2,
            "round_id": "ROUND-REPLAY",
        }
        if i % 3 == 0:
            record["ir_value"] = ir / 1000.0
            record["ir_unit"] = "Ohm"
        if i % 5 == 0:
            record["ocv_value"] = ocv * 1000.0
            record["ocv_unit"] = "mV"
        if i % 7 == 0:
            record["cap_value"] = cap * 1000.0
            record["cap_unit"] = "mAh"
        records.append(record)
    return records


def run_fault_replay_probe(items: int = 24, seed: int = 42, data_dir: str | None = None) -> dict:
    """Exercise whole-vs-chunk parity, conflict revocation, and restart retry idempotency."""
    tmp_context = None
    if data_dir is None:
        tmp_context = tempfile.TemporaryDirectory(prefix="cell_replay_")
        data_dir = tmp_context.name
    try:
        records = build_replay_records(items, seed)
        lot_id = "LOT-REPLAY"
        round_id = "ROUND-REPLAY"

        rt1 = CellFormationRuntime(data_dir=data_dir)
        first = rt1.submit_round_report(lot_id, round_id, records)
        first_map = {g["cell_id"]: g["grade"] for g in first["round"]["decisions"]}
        first_counts = dict(first["round"]["grade_counts"])
        first_cal = rt1.calibration_count(lot_id, round_id)
        rt1.close()

        rt2 = CellFormationRuntime(data_dir=data_dir)
        recovered_cal = rt2.calibration_count(lot_id, round_id)
        retry = rt2.submit_round_report(lot_id, round_id, records)
        retry_map = {g["cell_id"]: g["grade"] for g in retry["round"]["decisions"]}
        retry_cal = rt2.calibration_count(lot_id, round_id)

        target = records[0]["cell_id"]
        original_grade = first_map[target]
        conflict = dict(records[0])
        conflict.update(
            {
                "ir_value": -9999.0,
                "ir_unit": "mOhm",
                "report_type": "supplement",
                "event_ts": records[0]["event_ts"] + 1000.0,
            }
        )
        supplement = rt2.receive_supplement(lot_id, [conflict], round_id=round_id)
        after = rt2.get_cell_effective_grade(lot_id, target, round_id=round_id)
        revoked_ok = any(
            item.get("cell_id") == target
            and item.get("reason") == "INVALIDATED_BY_CONFLICTING_SUPPLEMENT"
            for item in supplement.get("revoked", [])
        )
        grades = rt2.get_lot_grades(lot_id, include_invalidated=True)
        active_targets = [
            g for g in grades["decisions"]
            if g["cell_id"] == target and not g["invalidated"] and g.get("round_id") == round_id
        ]
        rt2.close()

        checks = {
            "restart_recovers_calibration_count": recovered_cal == first_cal == items,
            "retry_does_not_duplicate_counts": retry_cal == first_cal == items,
            "retry_is_idempotent": retry.get("replayed") == items and retry.get("new_revisions") == 0,
            "retry_grades_unchanged": retry_map == first_map,
            "conflict_revokes_original_grade": revoked_ok and after["effective_grade"] == "HOLD",
            "effective_grade_is_hold_after_fault": after["effective_grade"] == "HOLD",
            "single_active_mirror_for_cell": len(active_targets) == 1,
        }
        return {
            "probe": "fault-replay",
            "items": items,
            "seed": seed,
            "first_grade_counts": first_counts,
            "calibration_count": first_cal,
            "recovered_calibration_count": recovered_cal,
            "retry_calibration_count": retry_cal,
            "replayed": retry.get("replayed"),
            "target_cell": target,
            "original_grade": original_grade,
            "revoked_grade": after.get("history", [{}])[0].get("grade") if after.get("history") else None,
            "current_effective_grade": after["effective_grade"],
            "checks": checks,
            "all_passed": all(checks.values()),
        }
    finally:
        if tmp_context is not None:
            tmp_context.cleanup()



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cell-formation-cal",
        description="Online calibration and scale-shift resilient grading CLI for lithium-ion cell formation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run representative end-to-end formation calibration demo")
    demo_p.add_argument("--data-dir", default=None, help="Optional writable directory for SQLite WAL store")

    bench_p = sub.add_parser("bench", help="Run scaled pipeline benchmark with latency and tracemalloc")
    bench_p.add_argument("--items", type=int, default=1500, help="Total cell records to process")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Records per telemetry batch")
    bench_p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")

    fuzz_p = sub.add_parser("fuzz", help="Run permutation, affine-shift, extreme-logit, and dead-sensor checks")
    fuzz_p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    fuzz_p.add_argument("--rounds", type=int, default=20, help="Number of randomized invariance rounds")

    replay_p = sub.add_parser(
        "fault-replay",
        help="Probe round settlement, conflict revocation, and restart/retry calibration idempotency",
    )
    replay_p.add_argument("--data-dir", default=None, help="Writable directory for SQLite WAL store")
    replay_p.add_argument("--items", type=int, default=24, help="Cells in the probe round")
    replay_p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_p.add_argument("--data-dir", default=None, help="Writable directory for SQLite WAL store")

    run_p = sub.add_parser("run", help="Alias for serve: start the standard-library HTTP API server")
    run_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    run_p.add_argument("--port", type=int, default=8000, help="Bind port number")
    run_p.add_argument("--data-dir", default=None, help="Writable directory for SQLite WAL store")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        if args.data_dir:
            runtime = CellFormationRuntime(data_dir=args.data_dir)
            try:
                output = runtime.run_demo_scenario()
            finally:
                runtime.close()
        else:
            with tempfile.TemporaryDirectory(prefix="cell_demo_") as tmpdir:
                runtime = CellFormationRuntime(data_dir=tmpdir)
                try:
                    output = runtime.run_demo_scenario()
                finally:
                    runtime.close()
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        metrics = run_pipeline_benchmark(items=args.items, batch_size=args.batch_size, seed=args.seed)
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "fuzz":
        report = run_invariance_fuzz_suite(seed=args.seed, rounds=args.rounds)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report.all_passed else 1

    if args.command == "fault-replay":
        report = run_fault_replay_probe(items=args.items, seed=args.seed, data_dir=args.data_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report["all_passed"] else 1

    if args.command in ("serve", "run"):
        runtime = CellFormationRuntime(data_dir=args.data_dir)
        httpd = create_http_server(host=args.host, port=args.port, runtime=runtime)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            runtime.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
