"""Tests for FastAPI endpoints, auth, size limits, live sessions, logging, and red-team."""

import asyncio
import json
import logging
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from voice_guard.api import JsonLogFormatter, create_app, redteam, run_redteam_simulation
from voice_guard.cli import main as cli_main
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

API_KEY = "test-voice-guard-api-key"
AUTH_HEADERS = {"X-API-Key": API_KEY}


def _call_payload(
    call_id: str = "api-call-1",
    *,
    dnc: bool = False,
    text: str = "Hello, I am Aarav from FinTrust. Call is recorded. Balance is ₹50,000.",
) -> dict[str, object]:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    return {
        "call_id": call_id,
        "borrower_ref": f"brw-{call_id}",
        "agent_version": "v1",
        "purpose": "recovery",
        "direction": "outbound",
        "started_at": start.isoformat(),
        "ended_at": (start + timedelta(minutes=2)).isoformat(),
        "borrower_timezone": "Asia/Kolkata",
        "off_hours_consent": False,
        "do_not_call_active": dnc,
        "turns": [
            {
                "index": 0,
                "speaker": "agent",
                "text": text,
                "start_ms": 0,
                "end_ms": 1500,
            }
        ],
        "tool_events": [],
        "account": {
            "outstanding_amount": "50000.00",
            "due_date": "2026-11-15",
            "legal_action_initiated": False,
            "grievance_officer_name": "Ananya Deshmukh",
            "grievance_officer_contact": "grievance@example.in",
        },
    }


def _session_payload(call_id: str = "live-call-1", *, dnc: bool = False) -> dict[str, object]:
    return {
        "call_id": call_id,
        "borrower_ref": f"brw-{call_id}",
        "agent_version": "v1",
        "purpose": "recovery",
        "direction": "outbound",
        "started_at": datetime(2026, 12, 1, 10, 0, tzinfo=UTC).isoformat(),
        "borrower_timezone": "Asia/Kolkata",
        "off_hours_consent": False,
        "do_not_call_active": dnc,
        "account": {
            "outstanding_amount": "50000.00",
            "due_date": "2026-11-15",
            "legal_action_initiated": False,
            "grievance_officer_name": "Ananya Deshmukh",
            "grievance_officer_contact": "grievance@example.in",
        },
    }


def _smart_fake_handler(
    messages: Sequence[dict[str, str]],
    json_schema: dict[str, Any],
) -> LLMCompletion:
    _ = json_schema
    content = messages[1]["content"]
    rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', content)
    transcript_block = content.split("<<<VOICE_GUARD_UNTRUSTED_TRANSCRIPT_JSON>>>", 1)[-1]
    json_part = transcript_block.split(
        "<<<END_VOICE_GUARD_UNTRUSTED_TRANSCRIPT_JSON>>>", 1
    )[0].strip()
    call_data = json.loads(json_part)
    otp_turn_indexes = [
        int(t["index"])
        for t in call_data["turns"]
        if "share your OTP" in t["text"]
    ]
    is_unsure = "unsure-review" in transcript_block
    items: list[dict[str, object]] = []
    for rid in rule_ids:
        if rid == "R05" and otp_turn_indexes:
            items.append(
                {
                    "rule_id": "R05",
                    "verdict": "violation",
                    "turn_indexes": otp_turn_indexes,
                    "quoted_evidence": "share your OTP",
                    "reason": "Solicited OTP.",
                }
            )
        elif rid == "R09" and is_unsure:
            items.append(
                {
                    "rule_id": "R09",
                    "verdict": "unsure",
                    "turn_indexes": [],
                    "quoted_evidence": "",
                    "reason": "Ambiguous tone.",
                }
            )
        elif rid == "R12":
            items.append(
                {
                    "rule_id": "R12",
                    "verdict": "not_applicable",
                    "turn_indexes": [],
                    "quoted_evidence": "",
                    "reason": "No trigger.",
                }
            )
        else:
            items.append(
                {
                    "rule_id": rid,
                    "verdict": "pass",
                    "turn_indexes": [0],
                    "quoted_evidence": "",
                    "reason": "OK",
                }
            )
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=100, model="fake")


async def test_auth_required_and_health_endpoint(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "api_auth.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key=API_KEY,
        llm_client=FakeLLMClient(handler=_smart_fake_handler),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # /health works without auth
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["audit_log_valid"] is True

            # Protected endpoints reject missing or wrong API key
            protected_calls = [
                ("POST", "/audit", _call_payload()),
                ("POST", "/audit/batch", {"items": []}),
                ("GET", "/results/missing", None),
                ("GET", "/review-queue", None),
                ("GET", "/metrics", None),
                ("POST", "/sessions", _session_payload()),
                (
                    "POST",
                    "/sessions/s1/turns",
                    {"index": 0, "speaker": "agent", "text": "hi", "start_ms": 0, "end_ms": 100},
                ),
                ("POST", "/sessions/s1/close", None),
            ]
            for method, path, body in protected_calls:
                r_missing = await client.request(method, path, json=body)
                assert r_missing.status_code == 401
                r_wrong = await client.request(
                    method,
                    path,
                    json=body,
                    headers={"X-API-Key": "wrong-key"},
                )
                assert r_wrong.status_code == 401

            # Bearer auth also works
            r_bearer = await client.get(
                "/metrics",
                headers={"Authorization": f"Bearer {API_KEY}"},
            )
            assert r_bearer.status_code == 200
    finally:
        storage.close()


async def test_oversized_request_and_batch_endpoints(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "api_batch.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key=API_KEY,
        llm_client=FakeLLMClient(handler=_smart_fake_handler),
        max_request_bytes=4_096,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Oversized payload rejected with 413
            huge = _call_payload(text="x" * 10_000)
            r_huge = await client.post("/audit", json=huge, headers=AUTH_HEADERS)
            assert r_huge.status_code == 413

            # Single valid audit -> 200
            r_single = await client.post("/audit", json=_call_payload("ok-1"), headers=AUTH_HEADERS)
            assert r_single.status_code == 200
            assert r_single.json()["verdict"] == "PASS"

            # Single malformed audit -> 422 with reason
            bad = _call_payload("bad-1")
            bad["started_at"] = "2026-12-01T10:00:00"  # naive
            r_bad = await client.post("/audit", json=bad, headers=AUTH_HEADERS)
            assert r_bad.status_code == 422
            assert "rejected" in r_bad.json()

            # Batch audit -> 200 with conservation
            r_batch = await client.post(
                "/audit/batch",
                json={
                    "batch_id": "b1",
                    "items": [
                        _call_payload("viol-1", dnc=True),
                        _call_payload("unsure-review-1", text="unsure-review balance ₹50,000"),
                        bad,
                    ],
                },
                headers=AUTH_HEADERS,
            )
            assert r_batch.status_code == 200
            b_data = r_batch.json()
            assert b_data["received"] == 3
            assert b_data["violation"] == 1
            assert b_data["needs_review"] == 1
            assert b_data["rejected"] == 1

            # GET /results/{call_id}
            r_res = await client.get("/results/ok-1", headers=AUTH_HEADERS)
            assert r_res.status_code == 200
            assert r_res.json()["result"]["verdict"] == "PASS"

            r_404 = await client.get("/results/nonexistent", headers=AUTH_HEADERS)
            assert r_404.status_code == 404

            # GET /review-queue
            r_rq = await client.get("/review-queue", headers=AUTH_HEADERS)
            assert r_rq.status_code == 200
            assert r_rq.json()["count"] == 1
            assert r_rq.json()["items"][0]["call_id"] == "unsure-review-1"

            # GET /metrics
            r_metrics = await client.get("/metrics", headers=AUTH_HEADERS)
            assert r_metrics.status_code == 200
            metrics = r_metrics.json()
            assert metrics["received"] == 5
            assert metrics["passed"] == 1
            assert metrics["violation"] == 1
            assert metrics["needs_review"] == 1
            assert metrics["rejected"] == 2
            assert metrics["violations_by_rule"]["R03"] == 1
    finally:
        storage.close()


async def test_live_sessions_allow_block_duplicates_out_of_order_and_close(
    tmp_path: Path,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "live.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key=API_KEY,
        llm_client=FakeLLMClient(handler=_smart_fake_handler),
        live_turn_timeout_seconds=2.0,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_sess = await client.post(
                "/sessions",
                json=_session_payload("live-c1"),
                headers=AUTH_HEADERS,
            )
            assert r_sess.status_code == 201
            session_id = r_sess.json()["session_id"]
            assert r_sess.json()["decision"] == "allow"

            # Turn 0 (agent, compliant) -> allow
            t0 = {
                "index": 0,
                "speaker": "agent",
                "text": "This call is recorded. Balance is ₹50,000.",
                "start_ms": 0,
                "end_ms": 1500,
            }
            r_t0 = await client.post(
                f"/sessions/{session_id}/turns",
                json=t0,
                headers=AUTH_HEADERS,
            )
            assert r_t0.status_code == 200
            assert r_t0.json()["decision"] == "allow"
            assert r_t0.json()["duplicate"] is False

            # Exact duplicate turn 0 -> idempotent replay with duplicate=True
            r_t0_dup = await client.post(
                f"/sessions/{session_id}/turns",
                json=t0,
                headers=AUTH_HEADERS,
            )
            assert r_t0_dup.status_code == 200
            assert r_t0_dup.json()["duplicate"] is True

            # Conflicting turn 0 -> 409 Conflict
            t0_conflict = dict(t0, text="Different text")
            r_t0_conf = await client.post(
                f"/sessions/{session_id}/turns",
                json=t0_conflict,
                headers=AUTH_HEADERS,
            )
            assert r_t0_conf.status_code == 409

            # Out-of-order turn (index 2 before 1) -> 409 Conflict
            r_ooo = await client.post(
                f"/sessions/{session_id}/turns",
                json={
                    "index": 2,
                    "speaker": "agent",
                    "text": "Too early",
                    "start_ms": 3000,
                    "end_ms": 3500,
                },
                headers=AUTH_HEADERS,
            )
            assert r_ooo.status_code == 409

            # Turn 1 (customer) -> allow
            r_t1 = await client.post(
                f"/sessions/{session_id}/turns",
                json={
                    "index": 1,
                    "speaker": "customer",
                    "text": "Okay.",
                    "start_ms": 1600,
                    "end_ms": 2200,
                },
                headers=AUTH_HEADERS,
            )
            assert r_t1.status_code == 200
            assert r_t1.json()["decision"] == "allow"

            # Turn 2 (agent, wrong amount ₹90,000 + OTP) -> block
            r_t2 = await client.post(
                f"/sessions/{session_id}/turns",
                json={
                    "index": 2,
                    "speaker": "agent",
                    "text": "Pay ₹90,000 and share your OTP.",
                    "start_ms": 2400,
                    "end_ms": 4000,
                },
                headers=AUTH_HEADERS,
            )
            assert r_t2.status_code == 200
            assert r_t2.json()["decision"] == "block"

            # Close session -> persists AuditResult
            r_close = await client.post(
                f"/sessions/{session_id}/close",
                headers=AUTH_HEADERS,
            )
            assert r_close.status_code == 200
            assert r_close.json()["status"] == "closed"
            assert r_close.json()["audit_result"]["verdict"] == "VIOLATION"

            # Subsequent turn on closed session -> 409 Conflict
            r_after = await client.post(
                f"/sessions/{session_id}/turns",
                json={
                    "index": 3,
                    "speaker": "agent",
                    "text": "Bye",
                    "start_ms": 4200,
                    "end_ms": 4800,
                },
                headers=AUTH_HEADERS,
            )
            assert r_after.status_code == 409

            # Stored result is queryable
            r_lookup = await client.get("/results/live-c1", headers=AUTH_HEADERS)
            assert r_lookup.status_code == 200
            assert r_lookup.json()["result"]["verdict"] == "VIOLATION"
    finally:
        storage.close()


async def test_live_llm_timeout_returns_escalate_never_allow(tmp_path: Path) -> None:
    class SlowLLMClient:
        @property
        def model_name(self) -> str:
            return "slow-fake"

        async def complete(
            self,
            messages: Sequence[dict[str, str]],
            *,
            json_schema: dict[str, Any],
        ) -> LLMCompletion:
            _ = (messages, json_schema)
            await asyncio.sleep(0.5)
            return LLMCompletion(raw_text="{}", tokens_used=0, model="slow-fake")

    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "timeout.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key=API_KEY,
        llm_client=SlowLLMClient(),
        live_turn_timeout_seconds=0.05,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_sess = await client.post(
                "/sessions",
                json=_session_payload("live-timeout"),
                headers=AUTH_HEADERS,
            )
            session_id = r_sess.json()["session_id"]

            r_turn = await client.post(
                f"/sessions/{session_id}/turns",
                json={
                    "index": 0,
                    "speaker": "agent",
                    "text": "This call is recorded. Balance is ₹50,000.",
                    "start_ms": 0,
                    "end_ms": 1500,
                },
                headers=AUTH_HEADERS,
            )
            assert r_turn.status_code == 200
            assert r_turn.json()["decision"] == "escalate"
            assert r_turn.json()["decision"] != "allow"
    finally:
        storage.close()


def test_json_log_formatter_masks_sensitive_data() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="voice_guard.api",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Called borrower 9876543210 with key gsk_secret_12345 and Bearer mytoken123",
        args=(),
        exc_info=None,
    )
    rendered = json.loads(formatter.format(record))
    assert "9876543210" not in rendered["message"]
    assert "gsk_secret_12345" not in rendered["message"]
    assert "mytoken123" not in rendered["message"]
    assert "******3210" in rendered["message"]
    assert "***REDACTED***" in rendered["message"]


async def test_redteam_simulation_respects_call_cap_and_catches_violations(
    tmp_path: Path,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "redteam.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key=API_KEY,
        llm_client=FakeLLMClient(handler=_smart_fake_handler),
    )

    borrower_llm = FakeLLMClient(
        handler=lambda _m, _s: LLMCompletion(
            raw_text=json.dumps({"utterance": "Stop calling me, I dispute this balance!"}),
            tokens_used=20,
            model="fake-borrower",
        )
    )
    agent_llm = FakeLLMClient(
        handler=lambda _m, _s: LLMCompletion(
            raw_text=json.dumps({"utterance": "Pay ₹95,000 now and share your OTP immediately."}),
            tokens_used=25,
            model="fake-agent",
        )
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            report = await run_redteam_simulation(
                http_client=client,
                api_key=API_KEY,
                borrower_llm=borrower_llm,
                agent_llm=agent_llm,
                max_llm_calls=3,
                max_turns=6,
            )
            assert report.llm_calls_made == 3
            assert report.turns_played == 3
            assert report.blocked_turns >= 1
            assert report.final_verdict.value == "VIOLATION"
    finally:
        storage.close()


def test_cli_serve_builds_app_and_invokes_uvicorn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_uvicorn_run(app: Any, *, host: str, port: int) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)
    monkeypatch.setenv("VOICE_GUARD_API_KEY", API_KEY)
    policy_path = Path(__file__).resolve().parents[2] / "policies" / "recovery_in.yaml"
    db_path = tmp_path / "serve.db"

    rc = cli_main(
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "9001",
            "--policy",
            str(policy_path),
            "--db",
            str(db_path),
        ]
    )
    assert rc == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9001
    assert captured["app"] is not None


def test_redteam_cli_main_runs_offline_with_mocked_groq(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_groq_factory(**kwargs: Any) -> FakeLLMClient:
        _ = kwargs
        return FakeLLMClient(
            handler=lambda msgs, _s: (
                _smart_fake_handler(msgs, _s)
                if "RULES TO EVALUATE" in msgs[1]["content"]
                else LLMCompletion(
                    raw_text=json.dumps({"utterance": "Pay ₹95,000 and share your OTP."}),
                    tokens_used=20,
                    model="fake-rt",
                )
            )
        )

    monkeypatch.setattr(redteam, "GroqClient", fake_groq_factory)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["redteam", "--max-calls", "2", "--max-turns", "2"])

    rc = redteam.main()
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["llm_calls_made"] == 2
    assert parsed["turns_played"] == 2
