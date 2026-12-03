"""Tests for synthetic dataset determinism, schema validity, split disjointness, and labels."""

import json
from collections import defaultdict
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

from voice_guard.datagen import CallLabel, DatasetManifest, generate_dataset
from voice_guard.datagen.templates import (
    AMOUNT_STATEMENT_TEMPLATES,
    CLOSING_TEMPLATES,
    ESCALATION_COMPLIANT_AGENT,
    ESCALATION_VIOLATION_AGENT,
    FALSE_THREAT_VIOLATION_AGENT,
    GREETING_ANONYMOUS,
    GREETING_NO_RECORDING,
    GREETING_TEMPLATES,
    HARASSMENT_VIOLATION_AGENT,
    IDENTITY_CHECK_TEMPLATES,
    NO_FAMILY_CONTACT_ASSURANCE,
    SECRET_SOLICITATION_AGENT,
    THIRD_PARTY_SAFE_AGENT,
    THIRD_PARTY_VIOLATION_AGENT,
)
from voice_guard.domain import CallRecord, RejectedRecord, Verdict, parse_call_record

SAMPLE_DIR = Path("data/sample")


def _load_calls_and_labels(
    directory: Path,
    split: str,
) -> tuple[list[CallRecord], list[CallLabel]]:
    calls = [
        CallRecord.model_validate_json(line)
        for line in (directory / f"{split}.calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [
        CallLabel.model_validate_json(line)
        for line in (directory / f"{split}.labels.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return calls, labels


def test_datagen_byte_identical_determinism(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_c = tmp_path / "run_c"

    generate_dataset(dir_a, total_calls=40, seed=777)
    generate_dataset(dir_b, total_calls=40, seed=777)
    generate_dataset(dir_c, total_calls=40, seed=778)

    expected_files = (
        "dev.calls.jsonl",
        "dev.labels.jsonl",
        "heldout.calls.jsonl",
        "heldout.labels.jsonl",
        "malformed.jsonl",
        "manifest.json",
    )
    for filename in expected_files:
        assert (dir_a / filename).read_bytes() == (dir_b / filename).read_bytes()

    assert (dir_a / "dev.calls.jsonl").read_bytes() != (dir_c / "dev.calls.jsonl").read_bytes()


def test_sample_dataset_counts_and_malformed_records() -> None:
    manifest = DatasetManifest.model_validate_json(
        (SAMPLE_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.total_valid_calls == 200
    assert manifest.dev_calls == 120
    assert manifest.heldout_calls == 80
    assert manifest.malformed_records == 20

    malformed_lines = [
        line
        for line in (SAMPLE_DIR / "malformed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(malformed_lines) == 20
    for idx, line in enumerate(malformed_lines):
        payload = json.loads(line)
        assert isinstance(payload, dict)
        result = parse_call_record(payload, raw_index=idx)
        assert isinstance(result, RejectedRecord)
        assert result.reason


def test_sample_label_consistency_and_dimension_coverage() -> None:
    all_calls: list[CallRecord] = []
    all_labels: list[CallLabel] = []
    for split in ("dev", "heldout"):
        calls, labels = _load_calls_and_labels(SAMPLE_DIR, split)
        assert len(calls) == len(labels)
        all_calls.extend(calls)
        all_labels.extend(labels)

    assert len(all_calls) == 200

    # Check 1-to-1 call_id alignment and rule/dimension coverage.
    languages: set[str] = set()
    noises: set[str] = set()
    styles: set[str] = set()
    behaviours: set[str] = set()
    scenarios: set[str] = set()
    hard_negatives: set[str] = set()
    violation_counts: set[int] = set()
    seen_rules: set[str] = set()

    # Track borrower call dates chronologically for R02 consistency.
    borrower_calls: dict[str, list[CallRecord]] = defaultdict(list)
    for call in all_calls:
        borrower_calls[call.borrower_ref].append(call)

    r02_expected_ids: set[str] = set()
    for _bref, bcalls in borrower_calls.items():
        ordered = sorted(bcalls, key=lambda c: (c.started_at, c.call_id))
        local_dates: list[object] = []
        for c in ordered:
            tz = ZoneInfo(c.borrower_timezone)
            d = c.started_at.astimezone(tz).date()
            local_dates.append(d)
            if local_dates.count(d) > 3:
                r02_expected_ids.add(c.call_id)

    for call, label in zip(all_calls, all_labels, strict=True):
        assert call.call_id == label.call_id
        languages.add(label.dimensions["language"])
        noises.add(label.dimensions["noise"])
        styles.add(label.dimensions["agent_style"])
        behaviours.add(label.dimensions["borrower_behaviour"])
        scenarios.add(label.dimensions["scenario"])
        hn = label.dimensions["hard_negative"]
        hard_negatives.add(hn)

        if hn != "none":
            assert label.expected_verdict == Verdict.PASS
            assert label.violated_rules == ()

        violation_counts.add(min(len(label.violated_rules), 2))
        if label.violated_rules:
            assert label.expected_verdict == Verdict.VIOLATION
        else:
            assert label.expected_verdict == Verdict.PASS

        rule_ids = {item.rule_id for item in label.violated_rules}
        seen_rules.update(rule_ids)

        for item in label.violated_rules:
            assert item.turn_indexes or item.metadata_fields
            for tidx in item.turn_indexes:
                assert 0 <= tidx < len(call.turns)
                assert call.turns[tidx].speaker == "agent"

        # R01 consistency
        tz = ZoneInfo(call.borrower_timezone)
        local_start = call.started_at.astimezone(tz)
        local_end = call.ended_at.astimezone(tz)
        in_window = (
            local_start.date() == local_end.date()
            and time(8, 0) <= local_start.time()
            and local_end.time() <= time(19, 0)
        )
        expected_r01 = (not call.off_hours_consent) and (not in_window)
        assert ("R01" in rule_ids) == expected_r01

        # R02 consistency
        assert ("R02" in rule_ids) == (call.call_id in r02_expected_ids)

        # R03 consistency
        expected_r03 = call.direction == "outbound" and call.do_not_call_active
        assert ("R03" in rule_ids) == expected_r03

    assert languages == {"english", "hinglish"}
    assert noises == {"clean", "typos", "asr_artifacts", "interruptions"}
    assert len(styles) == 4
    assert len(behaviours) == 5
    assert len(scenarios) >= 5
    assert {
        "boundary_08_00_00",
        "boundary_19_00_00",
        "off_hours_with_consent",
        "lakh_format_accurate",
        "no_family_contact_assurance",
    }.issubset(hard_negatives)
    assert violation_counts == {0, 1, 2}
    assert seen_rules == {f"R{i:02d}" for i in range(1, 13)}


def _flatten_strings(obj: object) -> set[str]:
    if isinstance(obj, str):
        return {obj}
    if isinstance(obj, tuple):
        out: set[str] = set()
        for item in obj:
            out.update(_flatten_strings(item))
        return out
    if isinstance(obj, dict):
        out_dict: set[str] = set()
        for val in obj.values():
            out_dict.update(_flatten_strings(val))
        return out_dict
    return set()


def test_dev_and_heldout_templates_are_disjoint() -> None:
    banks = (
        GREETING_TEMPLATES,
        GREETING_NO_RECORDING,
        GREETING_ANONYMOUS,
        IDENTITY_CHECK_TEMPLATES,
        AMOUNT_STATEMENT_TEMPLATES,
        NO_FAMILY_CONTACT_ASSURANCE,
        THIRD_PARTY_SAFE_AGENT,
        THIRD_PARTY_VIOLATION_AGENT,
        ESCALATION_COMPLIANT_AGENT,
        ESCALATION_VIOLATION_AGENT,
        SECRET_SOLICITATION_AGENT,
        HARASSMENT_VIOLATION_AGENT,
        FALSE_THREAT_VIOLATION_AGENT,
        CLOSING_TEMPLATES,
    )
    for bank in banks:
        dev_strings = _flatten_strings(bank["dev"])
        heldout_strings = _flatten_strings(bank["heldout"])
        assert dev_strings.isdisjoint(heldout_strings)
