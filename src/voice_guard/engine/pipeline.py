"""Bounded async audit pipeline with risk-ordered queueing, idempotency, and conservation."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.checks import (
    AttemptRecord,
    CheckContext,
    InMemoryAttemptRepository,
    mask_sensitive_text,
    run_registered_code_checks,
)
from voice_guard.domain import (
    AuditResult,
    CallRecord,
    RejectedRecord,
    RuleResult,
    Verdict,
    aggregate,
    parse_call_record,
)
from voice_guard.engine.hashing import compute_input_hash
from voice_guard.engine.risk import compute_risk_score
from voice_guard.llm import (
    PROMPT_VERSION,
    Clock,
    InMemoryLLMCache,
    LLMCache,
    LLMClient,
    SystemClock,
    evaluate_with_llm,
)
from voice_guard.policy import Policy, RuleDefinition
from voice_guard.storage import AuditLookupKey, AuditStorage

logger = logging.getLogger("voice_guard.engine")


class EngineConfig(BaseModel):
    """Execution settings for AuditEngine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workers: int = Field(default=8, ge=1)
    queue_maxsize: int = Field(default=64, ge=1)
    skip_llm_on_code_violation: bool = False
    prompt_version: str = Field(default=PROMPT_VERSION, min_length=1)
    model_name_when_unconfigured: str = Field(default="unconfigured", min_length=1)


class BatchAuditSummary(BaseModel):
    """Conservation-checked summary of a batch audit execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_id: str = Field(min_length=1)
    received: int = Field(ge=0)
    passed: int = Field(ge=0)
    violation: int = Field(ge=0)
    needs_review: int = Field(ge=0)
    rejected: int = Field(ge=0)
    results: tuple[AuditResult, ...]
    rejected_records: tuple[RejectedRecord, ...]


@dataclass(frozen=True, slots=True)
class _PendingWork:
    key: AuditLookupKey
    call: CallRecord
    code_results: tuple[RuleResult, ...]
    code_retryable: bool
    risk_score: float


@dataclass(order=True, slots=True)
class _QueueItem:
    priority: float
    seq: int
    work: _PendingWork | None = field(compare=False)


def _merge_code_and_llm_results(
    code_results: tuple[RuleResult, ...],
    llm_results: tuple[RuleResult, ...],
    *,
    llm_covered_rule_ids: set[str],
) -> tuple[RuleResult, ...]:
    merged: list[RuleResult] = []
    for rr in code_results:
        # Never drop a code VIOLATION (Invariant I2); only replace uncertain hybrid handoffs.
        if (
            rr.rule_id in llm_covered_rule_ids
            and rr.verdict == Verdict.NEEDS_REVIEW
        ):
            continue
        merged.append(rr)
    merged.extend(llm_results)
    return tuple(merged)


class AuditEngine:
    """Orchestrates validation, code checks, LLM judging, aggregation, and persistence."""

    def __init__(
        self,
        *,
        policy: Policy,
        storage: AuditStorage,
        llm_client: LLMClient | None = None,
        clock: Clock | None = None,
        cache: LLMCache | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self._policy = policy
        self._storage = storage
        self._llm_client = llm_client
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._cache: LLMCache = cache if cache is not None else InMemoryLLMCache()
        self._config = config if config is not None else EngineConfig()

    @property
    def effective_model_name(self) -> str:
        """Model name recorded on lookup keys for this engine configuration."""
        if self._llm_client is not None:
            return self._llm_client.model_name
        return self._config.model_name_when_unconfigured

    def _make_lookup_key(self, call: CallRecord, input_hash: str) -> AuditLookupKey:
        return AuditLookupKey(
            call_id=call.call_id,
            input_hash=input_hash,
            policy_version=self._policy.version,
            model=self.effective_model_name,
            prompt_version=self._config.prompt_version,
        )

    def _select_llm_rules(
        self,
        code_results: tuple[RuleResult, ...],
    ) -> tuple[RuleDefinition, ...]:
        code_by_id = {rr.rule_id: rr for rr in code_results}
        selected: list[RuleDefinition] = []
        for rule in self._policy.rules:
            if not rule.enabled:
                continue
            if rule.type == "llm":
                selected.append(rule)
            elif rule.type == "hybrid":
                code_rr = code_by_id.get(rule.id)
                # R04 goes to LLM only when code stage was uncertain (NEEDS_REVIEW);
                # other hybrid rules (e.g. R05) or unrun rules go to LLM unless code violated.
                if code_rr is None or code_rr.verdict == Verdict.NEEDS_REVIEW:
                    selected.append(rule)
        return tuple(selected)

    async def _process_work(
        self,
        work: _PendingWork,
        *,
        defer_llm_for_daily_budget: bool = False,
    ) -> tuple[AuditResult, bool]:
        started_monotonic = self._clock.now()
        try:
            llm_rules = self._select_llm_rules(work.code_results)
            has_code_violation = any(rr.verdict == Verdict.VIOLATION for rr in work.code_results)

            llm_results: tuple[RuleResult, ...] = ()
            tokens_used = 0
            llm_retryable = False
            llm_covered: set[str] = set()
            daily_budget_exhausted = False

            if llm_rules:
                if self._config.skip_llm_on_code_violation and has_code_violation:
                    llm_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="llm",
                            reason=(
                                "Skipped LLM judge because code stage already found a violation."
                            ),
                        )
                        for rule in llm_rules
                    )
                    llm_covered = {rule.id for rule in llm_rules}
                elif defer_llm_for_daily_budget:
                    llm_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="llm",
                            reason=(
                                "Daily Groq budget exhausted; safe to retry after the quota resets."
                            ),
                        )
                        for rule in llm_rules
                    )
                    llm_retryable = True
                    llm_covered = {rule.id for rule in llm_rules}
                else:
                    outcome = await evaluate_with_llm(
                        work.call,
                        llm_rules,
                        policy_version=self._policy.version,
                        input_hash=work.key.input_hash,
                        client=self._llm_client,
                        cache=self._cache,
                        prompt_version=self._config.prompt_version,
                    )
                    llm_results = outcome.rule_results
                    tokens_used = outcome.tokens_used
                    llm_retryable = outcome.is_retryable
                    daily_budget_exhausted = outcome.daily_budget_exhausted
                    llm_covered = {rule.id for rule in llm_rules}

            merged_results = _merge_code_and_llm_results(
                work.code_results,
                llm_results,
                llm_covered_rule_ids=llm_covered,
            )
            verdict = aggregate(merged_results, self._policy.enabled_rule_ids)
            latency_ms = max(0.0, (self._clock.now() - started_monotonic) * 1000.0)
            audit_result = AuditResult(
                call_id=work.call.call_id,
                input_hash=work.key.input_hash,
                policy_version=self._policy.version,
                policy_hash=self._policy.content_hash,
                verdict=verdict,
                rule_results=merged_results,
                latency_ms=round(latency_ms, 3),
                tokens_used=tokens_used,
            )
            is_retryable = work.code_retryable or llm_retryable
            stored = self._storage.save_audit(
                work.key,
                audit_result,
                is_retryable=is_retryable,
                recorded_at=self._clock.utc_now(),
            )
            return stored.result, daily_budget_exhausted
        except Exception as exc:
            logger.exception(
                "Worker error auditing call_id=%s",
                mask_sensitive_text(work.call.call_id),
            )
            latency_ms = max(0.0, (self._clock.now() - started_monotonic) * 1000.0)
            fallback_results = tuple(
                RuleResult(
                    rule_id=rule.id,
                    verdict=Verdict.NEEDS_REVIEW,
                    severity=rule.severity,
                    evidence=(),
                    source="code",
                    reason=f"Pipeline worker failure ({type(exc).__name__}).",
                )
                for rule in self._policy.rules
                if rule.enabled
            )
            fallback = AuditResult(
                call_id=work.call.call_id,
                input_hash=work.key.input_hash,
                policy_version=self._policy.version,
                policy_hash=self._policy.content_hash,
                verdict=aggregate(fallback_results, self._policy.enabled_rule_ids),
                rule_results=fallback_results,
                latency_ms=round(latency_ms, 3),
                tokens_used=0,
            )
            self._storage.save_audit(
                work.key,
                fallback,
                is_retryable=True,
                recorded_at=self._clock.utc_now(),
            )
            return fallback, False

    def _parse_item(
        self,
        raw_index: int,
        item: Mapping[str, object] | CallRecord | str,
    ) -> CallRecord | RejectedRecord:
        if isinstance(item, CallRecord):
            return item
        if isinstance(item, str):
            try:
                loaded = json.loads(item)
            except json.JSONDecodeError as exc:
                return RejectedRecord(
                    call_id=None,
                    raw_index=raw_index,
                    reason=f"Invalid JSON at line {raw_index + 1}: {exc.msg}",
                )
            if not isinstance(loaded, dict):
                return RejectedRecord(
                    call_id=None,
                    raw_index=raw_index,
                    reason=f"Expected JSON object at line {raw_index + 1}.",
                )
            return parse_call_record(loaded, raw_index=raw_index)
        return parse_call_record(item, raw_index=raw_index)

    async def audit_batch(
        self,
        raw_items: Sequence[Mapping[str, object] | CallRecord | str],
        *,
        batch_id: str | None = None,
    ) -> BatchAuditSummary:
        """Audit a batch of raw records or JSON lines with backpressure and conservation."""
        resolved_batch_id = batch_id or (
            "batch-"
            + hashlib.sha256(
                f"{len(raw_items)}|{self._policy.content_hash}".encode()
            ).hexdigest()[:12]
        )
        now_utc = self._clock.utc_now()

        parsed_entries: list[CallRecord | RejectedRecord] = []
        valid_calls: list[CallRecord] = []
        rejected_records: list[RejectedRecord] = []

        for idx, raw_item in enumerate(raw_items):
            parsed = self._parse_item(idx, raw_item)
            parsed_entries.append(parsed)
            if isinstance(parsed, RejectedRecord):
                rejected_records.append(parsed)
                self._storage.record_rejected(
                    resolved_batch_id,
                    parsed,
                    recorded_at=now_utc,
                )
            else:
                valid_calls.append(parsed)

        # Preload full R02 attempt history (stored + current batch) so order never matters (I7).
        if valid_calls:
            batch_attempts = tuple(
                AttemptRecord(
                    call_id=call.call_id,
                    borrower_ref=call.borrower_ref,
                    started_at=call.started_at,
                    input_hash=compute_input_hash(call),
                )
                for call in valid_calls
            )
            self._storage.record_attempts(batch_attempts)
            borrower_refs = {call.borrower_ref for call in valid_calls}
            prior_attempts = self._storage.list_attempts(borrower_refs)
            attempt_repo = InMemoryAttemptRepository.from_calls(
                valid_calls,
                prior_attempts=prior_attempts,
            )
        else:
            attempt_repo = InMemoryAttemptRepository()

        check_ctx = CheckContext(attempt_repo=attempt_repo)

        # Deduplicate work items by composite AuditLookupKey; skip already-complete records.
        completed_by_key: dict[AuditLookupKey, AuditResult] = {}
        pending_by_key: dict[AuditLookupKey, _PendingWork] = {}
        slot_keys: list[AuditLookupKey | None] = []

        for entry in parsed_entries:
            if isinstance(entry, RejectedRecord):
                slot_keys.append(None)
                continue
            input_hash = compute_input_hash(entry)
            key = self._make_lookup_key(entry, input_hash)
            slot_keys.append(key)

            if key in completed_by_key or key in pending_by_key:
                continue

            existing = self._storage.get_audit(key)
            if existing is not None and not existing.is_retryable:
                completed_by_key[key] = existing.result
                continue

            code_results = run_registered_code_checks(entry, self._policy, check_ctx)
            code_retryable = any(
                rr.verdict == Verdict.NEEDS_REVIEW and rr.reason.startswith("Check execution error")
                for rr in code_results
            )
            risk_score = compute_risk_score(entry, code_results)
            pending_by_key[key] = _PendingWork(
                key=key,
                call=entry,
                code_results=code_results,
                code_retryable=code_retryable,
                risk_score=risk_score,
            )

        if pending_by_key:
            ordered_work = sorted(
                pending_by_key.values(),
                key=lambda w: (-w.risk_score, w.call.call_id),
            )
            worker_count = min(self._config.workers, len(ordered_work))
            queue: asyncio.PriorityQueue[_QueueItem] = asyncio.PriorityQueue(
                maxsize=self._config.queue_maxsize
            )
            daily_budget_exhausted = asyncio.Event()

            async def _producer() -> None:
                seq = 0
                for work in ordered_work:
                    await queue.put(
                        _QueueItem(priority=-work.risk_score, seq=seq, work=work)
                    )
                    seq += 1
                for _ in range(worker_count):
                    await queue.put(
                        _QueueItem(priority=float("inf"), seq=seq, work=None)
                    )
                    seq += 1

            async def _worker() -> None:
                while True:
                    item = await queue.get()
                    try:
                        if item.work is None:
                            return
                        result, hit_daily_budget = await self._process_work(
                            item.work,
                            defer_llm_for_daily_budget=daily_budget_exhausted.is_set(),
                        )
                        completed_by_key[item.work.key] = result
                        if hit_daily_budget:
                            daily_budget_exhausted.set()
                    finally:
                        queue.task_done()

            async with asyncio.TaskGroup() as tg:
                tg.create_task(_producer())
                for _ in range(worker_count):
                    tg.create_task(_worker())

        ordered_results: list[AuditResult] = []
        passed_count = 0
        violation_count = 0
        needs_review_count = 0

        for key_or_none in slot_keys:
            if key_or_none is None:
                continue
            result = completed_by_key[key_or_none]
            ordered_results.append(result)
            if result.verdict == Verdict.PASS:
                passed_count += 1
            elif result.verdict == Verdict.VIOLATION:
                violation_count += 1
            else:
                needs_review_count += 1

        return BatchAuditSummary(
            batch_id=resolved_batch_id,
            received=len(raw_items),
            passed=passed_count,
            violation=violation_count,
            needs_review=needs_review_count,
            rejected=len(rejected_records),
            results=tuple(ordered_results),
            rejected_records=tuple(rejected_records),
        )

    async def audit_jsonl_file(
        self,
        path: Path | str,
        *,
        batch_id: str | None = None,
    ) -> BatchAuditSummary:
        """Load non-empty lines from a JSONL file and audit the batch."""
        file_path = Path(path)
        lines = [
            line
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        resolved_batch_id = batch_id or f"file:{file_path.name}"
        return await self.audit_batch(lines, batch_id=resolved_batch_id)
