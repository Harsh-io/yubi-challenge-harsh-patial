"""Live session manager for turn-by-turn guardrail evaluation."""

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from voice_guard.api.schemas import (
    CloseSessionResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    LiveDecision,
    TurnDecisionResponse,
    TurnSubmissionRequest,
)
from voice_guard.checks import (
    AttemptRecord,
    CheckContext,
    InMemoryAttemptRepository,
    run_registered_code_checks,
)
from voice_guard.domain import (
    AccountFacts,
    AuditResult,
    CallRecord,
    RuleResult,
    ToolEvent,
    Turn,
    Verdict,
    aggregate,
)
from voice_guard.engine import AuditEngine, compute_input_hash
from voice_guard.llm import Clock, LLMCache, LLMClient, SystemClock, evaluate_with_llm
from voice_guard.policy import Policy, RuleDefinition
from voice_guard.storage import AuditStorage


class SessionNotFoundError(KeyError):
    """Raised when a live session_id does not exist."""


class SessionConflictError(ValueError):
    """Raised on duplicate-session ID, conflicting turn, out-of-order turn, or closed session."""


@dataclass(slots=True)
class _LiveSession:
    session_id: str
    call_id: str
    borrower_ref: str
    agent_version: str
    direction: Literal["outbound", "inbound"]
    started_at: datetime
    borrower_timezone: str
    off_hours_consent: bool
    do_not_call_active: bool
    account: AccountFacts
    turns: list[Turn] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    tool_events_by_turn: dict[int, tuple[ToolEvent, ...]] = field(default_factory=dict)
    decisions: dict[int, TurnDecisionResponse] = field(default_factory=dict)
    closed: bool = False
    closed_result: AuditResult | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _verdict_to_decision(verdict: Verdict) -> LiveDecision:
    if verdict == Verdict.VIOLATION:
        return "block"
    if verdict == Verdict.NEEDS_REVIEW:
        return "escalate"
    return "allow"


class LiveSessionManager:
    """Manages active live recovery call sessions and per-turn compliance checks."""

    def __init__(
        self,
        *,
        policy: Policy,
        storage: AuditStorage,
        engine: AuditEngine,
        llm_client: LLMClient | None = None,
        cache: LLMCache | None = None,
        clock: Clock | None = None,
        turn_timeout_seconds: float = 2.0,
    ) -> None:
        self._policy = policy
        self._storage = storage
        self._engine = engine
        self._llm_client = llm_client
        self._cache = cache
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._turn_timeout_seconds = turn_timeout_seconds
        self._sessions: dict[str, _LiveSession] = {}
        self._sessions_lock = asyncio.Lock()

    async def create_session(self, req: CreateSessionRequest) -> CreateSessionResponse:
        """Create a new live session and evaluate initial metadata rules (R01-R03)."""
        try:
            ZoneInfo(req.borrower_timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {req.borrower_timezone!r}") from exc

        session_id = req.session_id or uuid.uuid4().hex
        initial_call = CallRecord(
            call_id=req.call_id,
            borrower_ref=req.borrower_ref,
            agent_version=req.agent_version,
            purpose=req.purpose,
            direction=req.direction,
            started_at=req.started_at,
            ended_at=req.started_at,
            borrower_timezone=req.borrower_timezone,
            off_hours_consent=req.off_hours_consent,
            do_not_call_active=req.do_not_call_active,
            turns=(),
            tool_events=(),
            account=req.account,
        )

        async with self._sessions_lock:
            if session_id in self._sessions:
                raise SessionConflictError(f"Session {session_id!r} already exists.")
            session = _LiveSession(
                session_id=session_id,
                call_id=req.call_id,
                borrower_ref=req.borrower_ref,
                agent_version=req.agent_version,
                direction=req.direction,
                started_at=req.started_at,
                borrower_timezone=req.borrower_timezone,
                off_hours_consent=req.off_hours_consent,
                do_not_call_active=req.do_not_call_active,
                account=req.account,
            )
            self._sessions[session_id] = session

        self._storage.record_attempts(
            (
                AttemptRecord(
                    call_id=req.call_id,
                    borrower_ref=req.borrower_ref,
                    started_at=req.started_at,
                    input_hash=compute_input_hash(initial_call),
                ),
            )
        )
        prior = self._storage.list_attempts((req.borrower_ref,))
        attempt_repo = InMemoryAttemptRepository.from_calls(
            (initial_call,),
            prior_attempts=prior,
        )
        code_results = run_registered_code_checks(
            initial_call,
            self._policy,
            CheckContext(attempt_repo=attempt_repo),
        )
        metadata_results = tuple(rr for rr in code_results if rr.rule_id in {"R01", "R02", "R03"})
        verdict = aggregate(metadata_results, [r.rule_id for r in metadata_results])
        decision = _verdict_to_decision(verdict)
        reasons = tuple(
            f"{rr.rule_id}: {rr.reason}"
            for rr in metadata_results
            if rr.verdict != Verdict.PASS
        )
        return CreateSessionResponse(
            session_id=session_id,
            call_id=req.call_id,
            status="active",
            decision=decision,
            reasons=reasons,
        )

    def _build_call_snapshot(
        self,
        session: _LiveSession,
        turns: tuple[Turn, ...],
        tool_events: tuple[ToolEvent, ...],
    ) -> CallRecord:
        last_ms = max((t.end_ms for t in turns), default=0)
        ended_at = session.started_at + timedelta(milliseconds=last_ms)
        direction_val: Literal["outbound", "inbound"] = (
            "inbound" if session.direction == "inbound" else "outbound"
        )
        return CallRecord(
            call_id=session.call_id,
            borrower_ref=session.borrower_ref,
            agent_version=session.agent_version,
            purpose="recovery",
            direction=direction_val,
            started_at=session.started_at,
            ended_at=ended_at,
            borrower_timezone=session.borrower_timezone,
            off_hours_consent=session.off_hours_consent,
            do_not_call_active=session.do_not_call_active,
            turns=turns,
            tool_events=tool_events,
            account=session.account,
        )

    def _select_live_llm_rules(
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
                if code_rr is None or code_rr.verdict == Verdict.NEEDS_REVIEW:
                    selected.append(rule)
        return tuple(selected)

    async def submit_turn(
        self,
        session_id: str,
        req: TurnSubmissionRequest,
    ) -> TurnDecisionResponse:
        """Evaluate a proposed turn safely, handling duplicates, ordering, and LLM timeouts."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Unknown session_id {session_id!r}.")

        async with session.lock:
            if session.closed:
                raise SessionConflictError(f"Session {session_id!r} is already closed.")

            new_turn = Turn(
                index=req.index,
                speaker=req.speaker,
                text=req.text,
                start_ms=req.start_ms,
                end_ms=req.end_ms,
            )

            expected_idx = len(session.turns)
            if req.index < expected_idx:
                existing_turn = session.turns[req.index]
                existing_events = session.tool_events_by_turn.get(req.index, ())
                if existing_turn == new_turn and existing_events == req.tool_events:
                    return session.decisions[req.index].model_copy(update={"duplicate": True})
                raise SessionConflictError(
                    f"Conflicting duplicate turn at index {req.index}."
                )

            if req.index > expected_idx:
                raise SessionConflictError(
                    f"Out-of-order turn: expected index {expected_idx}, got {req.index}."
                )

            candidate_turns = (*session.turns, new_turn)
            candidate_events = (*session.tool_events, *req.tool_events)
            candidate_call = self._build_call_snapshot(
                session,
                candidate_turns,
                candidate_events,
            )

            if new_turn.speaker == "customer":
                decision_resp = TurnDecisionResponse(
                    session_id=session_id,
                    turn_index=req.index,
                    decision="allow",
                    verdict=Verdict.PASS,
                    duplicate=False,
                    reasons=(),
                    rule_results=(),
                )
                session.turns.append(new_turn)
                session.tool_events.extend(req.tool_events)
                session.tool_events_by_turn[req.index] = req.tool_events
                session.decisions[req.index] = decision_resp
                return decision_resp

            prior = self._storage.list_attempts((session.borrower_ref,))
            attempt_repo = InMemoryAttemptRepository.from_calls(
                (candidate_call,),
                prior_attempts=prior,
            )
            code_results = run_registered_code_checks(
                candidate_call,
                self._policy,
                CheckContext(attempt_repo=attempt_repo),
            )

            llm_rules = self._select_live_llm_rules(code_results)
            llm_results: tuple[RuleResult, ...] = ()
            llm_covered: set[str] = set()

            if llm_rules:
                llm_covered = {rule.id for rule in llm_rules}
                try:
                    outcome = await asyncio.wait_for(
                        evaluate_with_llm(
                            candidate_call,
                            llm_rules,
                            policy_version=self._policy.version,
                            input_hash=compute_input_hash(candidate_call),
                            client=self._llm_client,
                            cache=self._cache,
                        ),
                        timeout=self._turn_timeout_seconds,
                    )
                    llm_results = outcome.rule_results
                except TimeoutError:
                    llm_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="llm",
                            reason=(
                                f"Live LLM check exceeded {self._turn_timeout_seconds}s time limit."
                            ),
                        )
                        for rule in llm_rules
                    )

            merged: list[RuleResult] = []
            for rr in code_results:
                if rr.rule_id in llm_covered and rr.verdict == Verdict.NEEDS_REVIEW:
                    continue
                merged.append(rr)
            merged.extend(llm_results)
            merged_tuple = tuple(merged)

            verdict = aggregate(merged_tuple, self._policy.enabled_rule_ids)
            decision = _verdict_to_decision(verdict)
            reasons = tuple(
                f"{rr.rule_id}: {rr.reason}"
                for rr in merged_tuple
                if rr.verdict != Verdict.PASS
            )

            decision_resp = TurnDecisionResponse(
                session_id=session_id,
                turn_index=req.index,
                decision=decision,
                verdict=verdict,
                duplicate=False,
                reasons=reasons,
                rule_results=merged_tuple,
            )
            session.turns.append(new_turn)
            session.tool_events.extend(req.tool_events)
            session.tool_events_by_turn[req.index] = req.tool_events
            session.decisions[req.index] = decision_resp
            return decision_resp

    async def close_session(self, session_id: str) -> CloseSessionResponse:
        """Finalize a live session and persist its full AuditResult via AuditEngine."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Unknown session_id {session_id!r}.")

        async with session.lock:
            if session.closed and session.closed_result is not None:
                return CloseSessionResponse(
                    session_id=session_id,
                    call_id=session.call_id,
                    status="closed",
                    audit_result=session.closed_result,
                )

            final_call = self._build_call_snapshot(
                session,
                tuple(session.turns),
                tuple(session.tool_events),
            )
            summary = await self._engine.audit_batch(
                [final_call],
                batch_id=f"session:{session_id}",
            )
            audit_result = summary.results[0]
            session.closed = True
            session.closed_result = audit_result
            return CloseSessionResponse(
                session_id=session_id,
                call_id=session.call_id,
                status="closed",
                audit_result=audit_result,
            )
