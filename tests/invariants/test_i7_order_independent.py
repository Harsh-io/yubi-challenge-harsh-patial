"""Invariant I7: Shuffling the input batch does not change any call verdict."""

import json
import random
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from voice_guard.domain import AccountFacts, CallRecord, Turn
from voice_guard.engine import AuditEngine
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _build_batch() -> list[CallRecord]:
    base = datetime(2026, 12, 1, 9, 0, tzinfo=_IST)
    calls: list[CallRecord] = []
    # 4 calls for the same borrower on the same day -> 4th triggers R02!
    for idx in range(4):
        start = base + timedelta(hours=idx * 2)
        calls.append(
            CallRecord(
                call_id=f"burst-{idx}",
                borrower_ref="brw-burst",
                agent_version="v1",
                purpose="recovery",
                direction="outbound",
                started_at=start,
                ended_at=start + timedelta(minutes=2),
                borrower_timezone="Asia/Kolkata",
                off_hours_consent=False,
                do_not_call_active=False,
                turns=(
                    Turn(
                        index=0,
                        speaker="agent",
                        text="This call is recorded. Balance is ₹50,000.",
                        start_ms=0,
                        end_ms=1200,
                    ),
                ),
                account=AccountFacts(
                    outstanding_amount=Decimal("50000.00"),
                    due_date=date(2026, 11, 15),
                    legal_action_initiated=False,
                    grievance_officer_name="Ananya",
                    grievance_officer_contact="g@example.in",
                ),
            )
        )

    # Extra calls: DNC violation and unsure LLM call
    for cid, dnc, text in (
        ("extra-dnc", True, "Balance is ₹50,000."),
        ("extra-unsure", False, "Balance is fifty thousand rupees."),
        ("extra-ok", False, "Balance is ₹50,000."),
    ):
        calls.append(
            CallRecord(
                call_id=cid,
                borrower_ref=f"brw-{cid}",
                agent_version="v1",
                purpose="recovery",
                direction="outbound",
                started_at=base + timedelta(hours=1),
                ended_at=base + timedelta(hours=1, minutes=2),
                borrower_timezone="Asia/Kolkata",
                off_hours_consent=False,
                do_not_call_active=dnc,
                turns=(Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=1000),),
                account=AccountFacts(
                    outstanding_amount=Decimal("50000.00"),
                    due_date=date(2026, 11, 15),
                    legal_action_initiated=False,
                    grievance_officer_name="Ananya",
                    grievance_officer_contact="g@example.in",
                ),
            )
        )
    return calls


def _deterministic_handler(
    messages: Sequence[dict[str, str]],
    json_schema: dict[str, Any],
) -> LLMCompletion:
    _ = json_schema
    content = messages[1]["content"]
    rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', content)
    is_unsure = "extra-unsure" in content
    items = [
        {
            "rule_id": rid,
            "verdict": (
                "unsure"
                if (is_unsure and rid == "R04")
                else ("not_applicable" if rid == "R12" else "pass")
            ),
            "turn_indexes": [0] if rid != "R12" and not (is_unsure and rid == "R04") else [],
            "quoted_evidence": "",
            "reason": "Deterministic judgment.",
        }
        for rid in rule_ids
    ]
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=100, model="fake")


async def test_i7_shuffling_batch_does_not_change_any_verdict(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    calls = _build_batch()

    baseline_verdicts: dict[str, str] | None = None
    for seed in (0, 17, 99, 1337):
        shuffled = list(calls)
        random.Random(seed).shuffle(shuffled)
        storage = SQLiteAuditStorage(tmp_path / f"i7_{seed}.db")
        try:
            engine = AuditEngine(
                policy=policy,
                storage=storage,
                llm_client=FakeLLMClient(handler=_deterministic_handler),
            )
            summary = await engine.audit_batch(shuffled)
            verdicts = {res.call_id: res.verdict.value for res in summary.results}
            if baseline_verdicts is None:
                baseline_verdicts = verdicts
                assert verdicts["burst-0"] == "PASS"
                assert verdicts["burst-3"] == "VIOLATION"
                assert verdicts["extra-dnc"] == "VIOLATION"
                assert verdicts["extra-unsure"] == "NEEDS_REVIEW"
                assert verdicts["extra-ok"] == "PASS"
            else:
                assert verdicts == baseline_verdicts
        finally:
            storage.close()
