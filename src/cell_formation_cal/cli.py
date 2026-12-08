"""Command-line interface for demo, bench, fuzz, and HTTP server modes."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile

from .cell_registry import run_invariance_fuzz_suite, run_pipeline_benchmark
from .runtime import CellFormationRuntime
from .server import create_http_server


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

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_p.add_argument("--data-dir", default=None, help="Writable directory for SQLite WAL store")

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

    if args.command == "serve":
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
