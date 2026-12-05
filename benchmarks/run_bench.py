"""Entrypoint for `make bench`: runs the 100,000-call simulated pipeline benchmark."""

import argparse
import asyncio
from pathlib import Path

from voice_guard.eval.bench import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Run voice-guard 100k pipeline benchmark.")
    parser.add_argument("--calls", type=int, default=100_000)
    parser.add_argument("--chunk-size", type=int, default=5_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--latency-ms", type=float, default=0.0)
    parser.add_argument("--error-rate", type=float, default=0.02)
    parser.add_argument("--sweep-calls", type=int, default=1_000)
    parser.add_argument("--sweep-latency-ms", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            total_calls=args.calls,
            chunk_size=args.chunk_size,
            workers=args.workers,
            fake_llm_latency_ms=args.latency_ms,
            fake_llm_error_rate=args.error_rate,
            sweep_calls=args.sweep_calls,
            sweep_latency_ms=args.sweep_latency_ms,
            seed=args.seed,
            reports_dir=args.reports_dir,
        )
    )
    print(
        f"[{report.simulation_label}] calls={report.total_calls} "
        f"elapsed={report.elapsed_seconds}s throughput={report.throughput_calls_per_sec}/s "
        f"peak_mem={report.peak_memory_mib}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
