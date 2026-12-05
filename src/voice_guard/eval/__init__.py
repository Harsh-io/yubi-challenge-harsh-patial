"""Evaluation harness, resumable caching, capacity sizing, and benchmark metrics."""

from voice_guard.eval.bench import (
    BenchReport,
    SimulatedBenchLLMClient,
    SweepPoint,
    format_bench_markdown,
    generate_benchmark_calls,
    run_benchmark,
)
from voice_guard.eval.cache import SQLiteLLMCache
from voice_guard.eval.capacity import CapacityEstimate, CapacityInputs, calculate_capacity
from voice_guard.eval.metrics import (
    RuleEvalMetrics,
    SplitEvalReport,
    WilsonInterval,
    evaluate_split_metrics,
    wilson_interval,
)
from voice_guard.eval.runner import (
    EvalMode,
    EvalRunReport,
    HardwareInfo,
    collect_hardware_info,
    format_eval_markdown,
    run_evaluation,
)

__all__ = [
    "BenchReport",
    "CapacityEstimate",
    "CapacityInputs",
    "EvalMode",
    "EvalRunReport",
    "HardwareInfo",
    "RuleEvalMetrics",
    "SQLiteLLMCache",
    "SimulatedBenchLLMClient",
    "SplitEvalReport",
    "SweepPoint",
    "WilsonInterval",
    "calculate_capacity",
    "collect_hardware_info",
    "evaluate_split_metrics",
    "format_bench_markdown",
    "format_eval_markdown",
    "generate_benchmark_calls",
    "run_benchmark",
    "run_evaluation",
    "wilson_interval",
]
