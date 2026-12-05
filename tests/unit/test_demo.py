"""Tests for the bounded end-to-end demo runner."""

import json
from pathlib import Path

import pytest

from voice_guard.demo import run_demo
from voice_guard.domain import Verdict
from voice_guard.storage import SQLiteAuditStorage


async def test_demo_runs_on_sample_calls_and_fails_closed_without_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_dir = Path("data/sample").resolve()
    policy_path = Path("policies/recovery_in.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    reports_dir = tmp_path / "reports"
    summary = await run_demo(
        sample_dir=sample_dir,
        policy_path=policy_path,
        reports_dir=reports_dir,
        groq_calls=4,
        deadline_seconds=60.0,
        run_invariants=False,
    )

    assert summary["sample_calls"] == 200
    assert summary["groq_configured"] is False
    assert summary["groq_judged"] == 0
    assert summary["audit_log_valid"] is True

    counts = summary["counts"]
    assert isinstance(counts, dict)
    assert counts["received"] == 200
    assert counts["passed"] == 0
    assert counts["violation"] > 0
    assert counts["needs_review"] > 0
    assert (
        counts["received"]
        == counts["passed"] + counts["violation"] + counts["needs_review"] + counts["rejected"]
    )

    assert (reports_dir / "demo_summary.json").exists()
    assert (reports_dir / "demo_report.json").exists()
    assert (reports_dir / "demo_report.md").exists()

    parsed_summary = json.loads((reports_dir / "demo_summary.json").read_text(encoding="utf-8"))
    assert parsed_summary["counts"]["received"] == 200

    # Verify NEEDS_REVIEW entries carry unjudged reasons while code violations stay VIOLATION.
    storage = SQLiteAuditStorage(reports_dir / "demo_state.db")
    try:
        for stored in storage.list_active_audits():
            if stored.result.verdict == Verdict.NEEDS_REVIEW:
                assert any(
                    rr.verdict == Verdict.NEEDS_REVIEW and rr.reason
                    for rr in stored.result.rule_results
                )
    finally:
        storage.close()
