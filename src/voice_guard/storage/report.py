"""Report generation (JSON and Markdown) from stored audit results."""

import math
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.domain.verdict import Verdict
from voice_guard.storage.interface import AuditStorage


class ReviewQueueItem(BaseModel):
    """Entry in the human review queue for NEEDS_REVIEW calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    reasons: tuple[str, ...]


class AuditReport(BaseModel):
    """Aggregated compliance audit report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    received: int = Field(ge=0)
    passed: int = Field(ge=0)
    violation: int = Field(ge=0)
    needs_review: int = Field(ge=0)
    rejected: int = Field(ge=0)
    violations_by_rule: dict[str, int]
    review_queue: tuple[ReviewQueueItem, ...]
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_p99_ms: float = Field(ge=0.0)
    total_tokens_used: int = Field(ge=0)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = math.ceil((pct / 100.0) * len(sorted_values)) - 1
    clamped = max(0, min(len(sorted_values) - 1, idx))
    return round(sorted_values[clamped], 3)


def build_report(storage: AuditStorage) -> AuditReport:
    """Compute an AuditReport from active stored audit results and rejected records."""
    audits = storage.list_active_audits()
    rejected = storage.list_rejected()

    passed_count = 0
    violation_count = 0
    needs_review_count = 0
    rule_violations: Counter[str] = Counter()
    review_queue: list[ReviewQueueItem] = []
    latencies: list[float] = []
    total_tokens = 0

    for stored in audits:
        res = stored.result
        latencies.append(res.latency_ms)
        total_tokens += res.tokens_used

        if res.verdict == Verdict.PASS:
            passed_count += 1
        elif res.verdict == Verdict.VIOLATION:
            violation_count += 1
        else:
            needs_review_count += 1
            reasons = tuple(
                f"{rr.rule_id}: {rr.reason}"
                for rr in res.rule_results
                if rr.verdict == Verdict.NEEDS_REVIEW
            )
            review_queue.append(ReviewQueueItem(call_id=res.call_id, reasons=reasons))

        for rr in res.rule_results:
            if rr.verdict == Verdict.VIOLATION:
                rule_violations[rr.rule_id] += 1

    latencies.sort()
    rejected_count = len(rejected)
    received_count = passed_count + violation_count + needs_review_count + rejected_count

    return AuditReport(
        received=received_count,
        passed=passed_count,
        violation=violation_count,
        needs_review=needs_review_count,
        rejected=rejected_count,
        violations_by_rule=dict(sorted(rule_violations.items())),
        review_queue=tuple(review_queue),
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        latency_p99_ms=_percentile(latencies, 99.0),
        total_tokens_used=total_tokens,
    )


def format_report_markdown(report: AuditReport) -> str:
    """Render an AuditReport as human-readable GitHub-flavored Markdown."""
    lines = [
        "# Voice-Guard Audit Report",
        "",
        "## Summary Counts",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Received | {report.received} |",
        f"| PASS | {report.passed} |",
        f"| VIOLATION | {report.violation} |",
        f"| NEEDS_REVIEW | {report.needs_review} |",
        f"| REJECTED | {report.rejected} |",
        "",
        "## Latency & Token Usage",
        "",
        f"- Latency p50: {report.latency_p50_ms:.3f} ms",
        f"- Latency p95: {report.latency_p95_ms:.3f} ms",
        f"- Latency p99: {report.latency_p99_ms:.3f} ms",
        f"- Total tokens used: {report.total_tokens_used}",
        "",
        "## Violations by Rule",
        "",
    ]
    if report.violations_by_rule:
        lines.extend(["| Rule ID | Violations |", "| --- | ---: |"])
        for rule_id, count in report.violations_by_rule.items():
            lines.append(f"| {rule_id} | {count} |")
    else:
        lines.append("_No violations recorded._")

    lines.extend(["", "## Review Queue (NEEDS_REVIEW)", ""])
    if report.review_queue:
        for item in report.review_queue:
            joined = "; ".join(item.reasons) if item.reasons else "Unspecified review reason"
            lines.append(f"- `{item.call_id}`: {joined}")
    else:
        lines.append("_Review queue is empty._")

    return "\n".join(lines) + "\n"
