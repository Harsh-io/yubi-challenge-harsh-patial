"""Capacity calculator for sizing TPM, workers, and daily LLM cost."""

import math

from pydantic import BaseModel, ConfigDict, Field


class CapacityInputs(BaseModel):
    """Inputs for capacity and cost sizing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calls_per_day: int = Field(ge=1)
    calling_window_hours: float = Field(gt=0.0, le=24.0)
    peak_factor: float = Field(ge=1.0)
    measured_tokens_per_call: float = Field(ge=0.0)
    measured_llm_latency_seconds: float = Field(gt=0.0)
    cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)


class CapacityEstimate(BaseModel):
    """Calculated capacity requirements from measured throughput and token metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inputs: CapacityInputs
    avg_calls_per_minute: float
    peak_calls_per_minute: float
    required_rpm: int = Field(ge=0)
    required_tpm: int = Field(ge=0)
    required_tpd: int = Field(ge=0)
    required_workers: int = Field(ge=1)
    estimated_daily_cost_usd: float = Field(ge=0.0)


def calculate_capacity(inputs: CapacityInputs) -> CapacityEstimate:
    """Calculate required RPM, TPM, TPD, concurrency workers, and daily cost."""
    window_minutes = inputs.calling_window_hours * 60.0
    avg_cpm = inputs.calls_per_day / window_minutes
    peak_cpm = avg_cpm * inputs.peak_factor
    peak_cps = peak_cpm / 60.0

    required_rpm = math.ceil(peak_cpm)
    required_tpm = math.ceil(peak_cpm * inputs.measured_tokens_per_call)
    required_tpd = math.ceil(inputs.calls_per_day * inputs.measured_tokens_per_call)
    required_workers = max(1, math.ceil(peak_cps * inputs.measured_llm_latency_seconds))
    daily_cost = round(
        (required_tpd / 1_000_000.0) * inputs.cost_per_million_tokens_usd,
        4,
    )

    return CapacityEstimate(
        inputs=inputs,
        avg_calls_per_minute=round(avg_cpm, 3),
        peak_calls_per_minute=round(peak_cpm, 3),
        required_rpm=required_rpm,
        required_tpm=required_tpm,
        required_tpd=required_tpd,
        required_workers=required_workers,
        estimated_daily_cost_usd=daily_cost,
    )
