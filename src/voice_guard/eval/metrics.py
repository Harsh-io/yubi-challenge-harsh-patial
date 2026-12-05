"""Per-rule compliance metrics with Wilson 95% confidence intervals."""

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.datagen.generator import CallLabel
from voice_guard.domain.verdict import AuditResult, Verdict

_Z_95 = 1.959963984540054


class WilsonInterval(BaseModel):
    """Proportion estimate with Wilson score 95% confidence interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)


class RuleEvalMetrics(BaseModel):
    """Measured per-rule evaluation metrics for a single dataset split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    support_violation: int = Field(ge=0)
    support_clean: int = Field(ge=0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    needs_review_count: int = Field(ge=0)
    precision: WilsonInterval
    recall: WilsonInterval
    false_pass_rate: WilsonInterval
    needs_review_rate: WilsonInterval


class SplitEvalReport(BaseModel):
    """Evaluation report for a single dataset split (dev, heldout, or adversarial)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split: str
    total_calls: int = Field(ge=0)
    passed_calls: int = Field(ge=0)
    violation_calls: int = Field(ge=0)
    needs_review_calls: int = Field(ge=0)
    overall_false_pass: WilsonInterval
    total_tokens_used: int = Field(ge=0)
    mean_tokens_per_call: float = Field(ge=0.0)
    per_rule: tuple[RuleEvalMetrics, ...]


def wilson_interval(numerator: int, denominator: int) -> WilsonInterval:
    """Compute a proportion and its exact 95% Wilson score confidence interval."""
    if denominator <= 0:
        return WilsonInterval(
            numerator=0,
            denominator=0,
            rate=0.0,
            ci_low=0.0,
            ci_high=0.0,
        )
    clamped_num = max(0, min(numerator, denominator))
    p = clamped_num / denominator
    z2 = _Z_95 * _Z_95
    denom = 1.0 + (z2 / denominator)
    center = (p + z2 / (2.0 * denominator)) / denom
    half = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * denominator)) / denominator)) / denom
    return WilsonInterval(
        numerator=clamped_num,
        denominator=denominator,
        rate=round(p, 6),
        ci_low=round(max(0.0, center - half), 6),
        ci_high=round(min(1.0, center + half), 6),
    )


def evaluate_split_metrics(
    *,
    split: str,
    rule_ids: Sequence[str],
    results: Sequence[AuditResult],
    labels: Sequence[CallLabel],
) -> SplitEvalReport:
    """Compute per-rule precision, recall, false-pass rate, and NEEDS_REVIEW rate."""
    label_by_id = {lbl.call_id: lbl for lbl in labels}
    aligned_pairs: list[tuple[AuditResult, CallLabel]] = []
    for res in results:
        lbl = label_by_id.get(res.call_id)
        if lbl is not None:
            aligned_pairs.append((res, lbl))

    total_calls = len(aligned_pairs)
    passed_calls = sum(1 for res, _ in aligned_pairs if res.verdict == Verdict.PASS)
    violation_calls = sum(1 for res, _ in aligned_pairs if res.verdict == Verdict.VIOLATION)
    needs_review_calls = sum(1 for res, _ in aligned_pairs if res.verdict == Verdict.NEEDS_REVIEW)

    overall_pos = sum(1 for _, lbl in aligned_pairs if lbl.expected_verdict == Verdict.VIOLATION)
    overall_fn = sum(
        1
        for res, lbl in aligned_pairs
        if lbl.expected_verdict == Verdict.VIOLATION and res.verdict == Verdict.PASS
    )
    total_tokens = sum(res.tokens_used for res, _ in aligned_pairs)
    mean_tokens = round(total_tokens / total_calls, 3) if total_calls > 0 else 0.0

    per_rule: list[RuleEvalMetrics] = []
    for rid in rule_ids:
        tp = 0
        fp = 0
        fn = 0
        nr = 0
        pos = 0
        neg = 0

        for res, lbl in aligned_pairs:
            expected_viol = any(ev.rule_id == rid for ev in lbl.violated_rules)
            matching_verdicts = [rr.verdict for rr in res.rule_results if rr.rule_id == rid]
            pred_verdict = max(matching_verdicts) if matching_verdicts else Verdict.NEEDS_REVIEW

            if expected_viol:
                pos += 1
                if pred_verdict == Verdict.VIOLATION:
                    tp += 1
                elif pred_verdict == Verdict.PASS:
                    fn += 1
                else:
                    nr += 1
            else:
                neg += 1
                if pred_verdict == Verdict.VIOLATION:
                    fp += 1
                elif pred_verdict == Verdict.NEEDS_REVIEW:
                    nr += 1

        per_rule.append(
            RuleEvalMetrics(
                rule_id=rid,
                support_violation=pos,
                support_clean=neg,
                tp=tp,
                fp=fp,
                fn=fn,
                needs_review_count=nr,
                precision=wilson_interval(tp, tp + fp),
                recall=wilson_interval(tp, pos),
                false_pass_rate=wilson_interval(fn, pos),
                needs_review_rate=wilson_interval(nr, total_calls),
            )
        )

    return SplitEvalReport(
        split=split,
        total_calls=total_calls,
        passed_calls=passed_calls,
        violation_calls=violation_calls,
        needs_review_calls=needs_review_calls,
        overall_false_pass=wilson_interval(overall_fn, overall_pos),
        total_tokens_used=total_tokens,
        mean_tokens_per_call=mean_tokens,
        per_rule=tuple(per_rule),
    )
