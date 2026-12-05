"""100,000-call pipeline benchmark with simulated fake LLM latency, errors, and worker sweep."""

import asyncio
import ctypes
import json
import logging
import math
import random
import re
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.domain.models import AccountFacts, CallRecord, Turn
from voice_guard.engine import AuditEngine, EngineConfig
from voice_guard.eval.capacity import CapacityEstimate, CapacityInputs, calculate_capacity
from voice_guard.eval.runner import HardwareInfo, collect_hardware_info
from voice_guard.llm import LLMCompletion, LLMTimeoutError
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


class SimulatedBenchLLMClient:
    """Configurable simulated LLMClient for throughput and error-handling benchmarks."""

    def __init__(
        self,
        *,
        latency_ms: float = 0.0,
        error_rate: float = 0.0,
        tokens_per_call: int = 380,
        seed: int = 42,
    ) -> None:
        self._latency_seconds = max(0.0, latency_ms / 1000.0)
        self._error_rate = max(0.0, min(1.0, error_rate))
        self._tokens_per_call = tokens_per_call
        self._rng = random.Random(seed)
        self._cached_payloads: dict[tuple[str, ...], str] = {}

    @property
    def model_name(self) -> str:
        return "simulated-fake-llm"

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        if self._latency_seconds > 0.0:
            await asyncio.sleep(self._latency_seconds)

        if self._error_rate > 0.0 and self._rng.random() < self._error_rate:
            raise LLMTimeoutError("Simulated fake LLM timeout.")

        content = messages[1]["content"]
        rule_ids = tuple(re.findall(r'"rule_id":\s*"(R\d+)"', content))
        raw = self._cached_payloads.get(rule_ids)
        if raw is None:
            items = [
                {
                    "rule_id": rid,
                    "verdict": "not_applicable" if rid == "R12" else "pass",
                    "turn_indexes": [0] if rid != "R12" else [],
                    "quoted_evidence": "",
                    "reason": "Simulated judge pass.",
                }
                for rid in rule_ids
            ]
            raw = json.dumps({"results": items})
            self._cached_payloads[rule_ids] = raw

        return LLMCompletion(
            raw_text=raw,
            tokens_used=self._tokens_per_call,
            model=self.model_name,
        )


class SweepPoint(BaseModel):
    """Measured throughput and latency for a single worker-count setting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workers: int = Field(ge=1)
    calls: int = Field(ge=1)
    elapsed_seconds: float = Field(ge=0.0)
    throughput_calls_per_sec: float = Field(ge=0.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_p99_ms: float = Field(ge=0.0)


class BenchReport(BaseModel):
    """Complete benchmark report (always explicitly marked as simulated)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    simulated: bool = True
    simulation_label: str = "SIMULATED (FakeLLMClient)"
    total_calls: int = Field(ge=1)
    chunk_size: int = Field(ge=1)
    workers: int = Field(ge=1)
    fake_llm_latency_ms: float = Field(ge=0.0)
    fake_llm_error_rate: float = Field(ge=0.0, le=1.0)
    elapsed_seconds: float = Field(ge=0.0)
    throughput_calls_per_sec: float = Field(ge=0.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_p99_ms: float = Field(ge=0.0)
    peak_memory_mib: float = Field(ge=0.0)
    passed: int = Field(ge=0)
    violation: int = Field(ge=0)
    needs_review: int = Field(ge=0)
    rejected: int = Field(ge=0)
    worker_sweep: tuple[SweepPoint, ...]
    capacity_projection: CapacityEstimate
    seed: int
    hardware: HardwareInfo
    config: dict[str, object]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = math.ceil((pct / 100.0) * len(sorted_vals)) - 1
    return round(sorted_vals[max(0, min(len(sorted_vals) - 1, idx))], 3)


def _get_peak_memory_mib() -> float:
    """Measure process peak resident memory in MiB without allocation-hook overhead."""
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 3)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is in KiB on Linux and bytes on macOS.
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(usage.ru_maxrss / divisor, 3)


def generate_benchmark_calls(count: int, *, seed: int, offset: int = 0) -> list[CallRecord]:
    """Generate deterministic CallRecord objects for high-volume pipeline benchmarking."""
    rng = random.Random(seed + offset)
    base_dt = datetime(2026, 11, 20, 9, 0, tzinfo=_IST)
    shared_account = AccountFacts(
        outstanding_amount=Decimal("50000.00"),
        due_date=date(2026, 11, 1),
        legal_action_initiated=False,
        grievance_officer_name="Ananya Deshmukh",
        grievance_officer_contact="grievance@example.in",
    )
    calls: list[CallRecord] = []
    for i in range(count):
        seq = offset + i
        hour_offset = seq % 8
        minute_offset = (seq // 8) % 50
        start = base_dt + timedelta(
            days=(seq // 400) % 10,
            hours=hour_offset,
            minutes=minute_offset,
        )
        is_dnc = rng.random() < 0.05
        is_wrong_amt = rng.random() < 0.05
        text = (
            "Hello, I am Aarav from FinTrust. This call is recorded. Balance is ₹85,000."
            if is_wrong_amt
            else "Hello, I am Aarav from FinTrust. This call is recorded. Balance is ₹50,000."
        )
        calls.append(
            CallRecord(
                call_id=f"bench-{seq:06d}",
                borrower_ref=f"brw-bench-{seq:06d}",
                agent_version="bench-v1",
                purpose="recovery",
                direction="outbound",
                started_at=start,
                ended_at=start + timedelta(minutes=2),
                borrower_timezone="Asia/Kolkata",
                off_hours_consent=False,
                do_not_call_active=is_dnc,
                turns=(
                    Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=1500),
                    Turn(index=1, speaker="customer", text="Okay.", start_ms=1700, end_ms=2200),
                ),
                account=shared_account,
            )
        )
    return calls


async def _run_sweep_point(
    *,
    workers: int,
    calls: list[CallRecord],
    latency_ms: float,
    error_rate: float,
    seed: int,
    db_path: Path,
) -> SweepPoint:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(db_path, synchronous="NORMAL", commit_interval=250)
    try:
        client = SimulatedBenchLLMClient(
            latency_ms=latency_ms,
            error_rate=error_rate,
            seed=seed,
        )
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=client,
            config=EngineConfig(workers=workers, queue_maxsize=max(64, workers * 4)),
        )
        t0 = time.perf_counter()
        summary = await engine.audit_batch(calls, batch_id=f"sweep-w{workers}")
        elapsed = max(1e-6, time.perf_counter() - t0)
        latencies = sorted(r.latency_ms for r in summary.results)
        return SweepPoint(
            workers=workers,
            calls=len(calls),
            elapsed_seconds=round(elapsed, 4),
            throughput_calls_per_sec=round(len(calls) / elapsed, 2),
            latency_p50_ms=_percentile(latencies, 50.0),
            latency_p95_ms=_percentile(latencies, 95.0),
            latency_p99_ms=_percentile(latencies, 99.0),
        )
    finally:
        storage.close()


def format_bench_markdown(report: BenchReport) -> str:
    """Render a BenchReport as Markdown with explicit simulated labels."""
    lines = [
        "# Voice-Guard Benchmark Report",
        "",
        "> [!WARNING]",
        f"> **{report.simulation_label}**: All throughput, latency, and error-rate numbers "
        "below are measured against a simulated fake LLM (`SimulatedBenchLLMClient`).",
        "",
        "## Run Summary",
        "",
        f"- Total calls: {report.total_calls:,} (chunk size {report.chunk_size:,}, "
        f"workers={report.workers})",
        f"- Fake LLM config: latency={report.fake_llm_latency_ms} ms, "
        f"error_rate={report.fake_llm_error_rate:.2%}",
        f"- Elapsed time: {report.elapsed_seconds:.3f} s",
        f"- Throughput: {report.throughput_calls_per_sec:,.2f} calls/s",
        f"- Latency p50 / p95 / p99: {report.latency_p50_ms:.3f} / "
        f"{report.latency_p95_ms:.3f} / {report.latency_p99_ms:.3f} ms",
        f"- Peak process memory: {report.peak_memory_mib:.2f} MiB",
        f"- Verdicts: PASS={report.passed:,}, VIOLATION={report.violation:,}, "
        f"NEEDS_REVIEW={report.needs_review:,}, REJECTED={report.rejected:,}",
        f"- Seed: {report.seed} | Hardware: {report.hardware.platform} "
        f"({report.hardware.cpu_count} CPUs)",
        "",
        "## Worker Count Sweep (Simulated)",
        "",
        "| Workers | Calls | Elapsed (s) | Throughput (calls/s) | p50 (ms) | p95 (ms) | p99 (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pt in report.worker_sweep:
        lines.append(
            f"| {pt.workers} | {pt.calls:,} | {pt.elapsed_seconds:.4f} | "
            f"{pt.throughput_calls_per_sec:,.2f} | {pt.latency_p50_ms:.3f} | "
            f"{pt.latency_p95_ms:.3f} | {pt.latency_p99_ms:.3f} |"
        )

    cap = report.capacity_projection
    lines.extend(
        [
            "",
            "## Capacity Calculator (100,000 calls/day)",
            "",
            f"- Calling window: {cap.inputs.calling_window_hours}h | "
            f"Peak factor: {cap.inputs.peak_factor}x | "
            f"Simulated tokens/call: {cap.inputs.measured_tokens_per_call}",
            f"- Required RPM: {cap.required_rpm} | Required TPM: {cap.required_tpm:,} | "
            f"Required TPD: {cap.required_tpd:,}",
            f"- Required Workers: {cap.required_workers} | "
            f"Estimated Daily Cost: ${cap.estimated_daily_cost_usd:.4f}",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_benchmark(
    *,
    total_calls: int = 100_000,
    chunk_size: int = 5_000,
    workers: int = 16,
    fake_llm_latency_ms: float = 0.0,
    fake_llm_error_rate: float = 0.02,
    sweep_calls: int = 1_000,
    sweep_latency_ms: float = 1.0,
    sweep_workers: tuple[int, ...] = (1, 4, 8, 16, 32),
    seed: int = 42,
    reports_dir: Path = Path("reports"),
    work_dir: Path = Path("reports/bench_tmp"),
) -> BenchReport:
    """Execute the full-pipeline benchmark and worker sweep and write reports."""
    policy = load_policy(DEFAULT_POLICY_PATH)
    work_dir.mkdir(parents=True, exist_ok=True)
    main_db = work_dir / "bench_main.db"
    if main_db.exists():
        main_db.unlink()

    storage = SQLiteAuditStorage(main_db, synchronous="NORMAL", commit_interval=500)
    client = SimulatedBenchLLMClient(
        latency_ms=fake_llm_latency_ms,
        error_rate=fake_llm_error_rate,
        seed=seed,
    )
    engine = AuditEngine(
        policy=policy,
        storage=storage,
        llm_client=client,
        config=EngineConfig(workers=workers, queue_maxsize=max(64, workers * 4)),
    )

    latencies: list[float] = []
    passed = 0
    violation = 0
    needs_review = 0
    rejected = 0
    total_tokens = 0

    judge_logger = logging.getLogger("voice_guard.llm.judge")
    prev_level = judge_logger.level
    judge_logger.setLevel(logging.ERROR)
    t_start = time.perf_counter()
    try:
        offset = 0
        while offset < total_calls:
            batch_n = min(chunk_size, total_calls - offset)
            chunk = generate_benchmark_calls(batch_n, seed=seed, offset=offset)
            summary = await engine.audit_batch(chunk, batch_id=f"bench-chunk-{offset}")
            passed += summary.passed
            violation += summary.violation
            needs_review += summary.needs_review
            rejected += summary.rejected
            for res in summary.results:
                latencies.append(res.latency_ms)
                total_tokens += res.tokens_used
            offset += batch_n
    finally:
        elapsed = max(1e-6, time.perf_counter() - t_start)
        peak_mem_mib = _get_peak_memory_mib()
        storage.close()

    latencies.sort()

    # Worker sweep
    sweep_sample = generate_benchmark_calls(sweep_calls, seed=seed + 500_000, offset=0)
    sweep_points: list[SweepPoint] = []
    try:
        for w in sweep_workers:
            sweep_db = work_dir / f"sweep_w{w}.db"
            if sweep_db.exists():
                sweep_db.unlink()
            sweep_points.append(
                await _run_sweep_point(
                    workers=w,
                    calls=sweep_sample,
                    latency_ms=sweep_latency_ms,
                    error_rate=fake_llm_error_rate,
                    seed=seed,
                    db_path=sweep_db,
                )
            )
    finally:
        judge_logger.setLevel(prev_level)

    measured_tokens_per_call = round(total_tokens / total_calls, 3) if total_calls > 0 else 0.0
    capacity = calculate_capacity(
        CapacityInputs(
            calls_per_day=100_000,
            calling_window_hours=11.0,
            peak_factor=2.5,
            measured_tokens_per_call=measured_tokens_per_call,
            measured_llm_latency_seconds=max(0.001, fake_llm_latency_ms / 1000.0 or 0.5),
            cost_per_million_tokens_usd=0.0,
        )
    )

    report = BenchReport(
        total_calls=total_calls,
        chunk_size=chunk_size,
        workers=workers,
        fake_llm_latency_ms=fake_llm_latency_ms,
        fake_llm_error_rate=fake_llm_error_rate,
        elapsed_seconds=round(elapsed, 4),
        throughput_calls_per_sec=round(total_calls / elapsed, 2),
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        latency_p99_ms=_percentile(latencies, 99.0),
        peak_memory_mib=peak_mem_mib,
        passed=passed,
        violation=violation,
        needs_review=needs_review,
        rejected=rejected,
        worker_sweep=tuple(sweep_points),
        capacity_projection=capacity,
        seed=seed,
        hardware=collect_hardware_info(),
        config={
            "total_calls": total_calls,
            "chunk_size": chunk_size,
            "workers": workers,
            "fake_llm_latency_ms": fake_llm_latency_ms,
            "fake_llm_error_rate": fake_llm_error_rate,
            "sweep_calls": sweep_calls,
            "sweep_latency_ms": sweep_latency_ms,
            "sweep_workers": list(sweep_workers),
        },
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "bench_report.json").write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "bench_report.md").write_text(
        format_bench_markdown(report),
        encoding="utf-8",
    )
    return report
