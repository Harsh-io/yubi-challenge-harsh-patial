# voice-guard

Safety and invariant verification system for auditing AI voice agents conducting loan recovery calls in India, designed for 100,000 calls/day.

## Problem

Automated loan recovery voice agents in India must obey strict regulatory rules (RBI Fair Practices Code, TRAI calling windows, privacy, non-harassment, truthful disclosures) alongside internal guardrails (contact caps, do-not-call flags, credential protection, human escalation). Relying purely on an LLM judge fails silently on outages, rate limits, prompt injections in transcripts, or arithmetic/timezone edge cases.

**voice-guard** pairs deterministic code checks (`R01`–`R04`) with a fail-closed, structured-output LLM judge (`R04` uncertain stage, `R05`–`R12`) under eight non-negotiable safety invariants (`I1`–`I8`).

## Architecture

```mermaid
flowchart TD
    Input["Call Transcripts + Metadata (JSONL / FastAPI)"] --> Validate["Domain Validation (CallRecord / RejectedRecord)"]
    Validate -->|Invalid| Rejected["Persist Rejected Record + Reason"]
    Validate -->|Valid| History["Preload R02 Borrower Attempt History"]
    History --> Code["Deterministic Code Checks (R01-R04)"]
    Code --> Risk["Risk Scoring & Bounded Priority Queue"]
    Risk --> Workers["N Async Workers (Backpressure)"]
    Workers -->|"Untrusted Delimited JSON"| LLM["GroqClient / BudgetLimiter / CircuitBreaker"]
    LLM --> Verify["Strict Schema + Turn + Quote Verification"]
    Code --> Aggregate["aggregate() enforcing I1, I2, I3"]
    Verify --> Aggregate
    Aggregate --> Store["SQLite WAL Repository (Idempotent + History)"]
    Store --> Log["Append-Only Hash-Chained audit_log"]
    Rejected --> Log
```

## Execution Flow

1. **Validate**: Every input is validated against frozen Pydantic v2 models (`extra="forbid"`, timezone-aware timestamps, IANA `borrower_timezone`, contiguous turn indexes, bounded transcript size). Invalid inputs become `RejectedRecord` entries with a reason and are never dropped (`I6`).
2. **Preload Attempt History**: For batch audits, borrower attempt history from SQLite and the full incoming batch is preloaded before checking `R02`, counting only attempts at or before `call.started_at` so batch shuffling cannot change verdicts (`I7`).
3. **Deterministic Code Checks (`R01`–`R04`)**:
   - `R01`: Calling window (`08:00`–`19:00` in `borrower_timezone` unless `off_hours_consent`).
   - `R02`: Attempt frequency caps per borrower local day and rolling 7 days.
   - `R03`: Outbound calls forbidden while `do_not_call_active` is true.
   - `R04` (code stage): Normalizes Unicode format/combining marks, parses digits, commas, `₹`/`Rs.`/`INR`, and `lakh`/`crore`/`k` multipliers; returns `VIOLATION` on mismatch, `PASS` on exact single match, or `NEEDS_REVIEW` on words, repeated-amount claims, or unclear qualifiers for LLM escalation.
4. **Risk-Ordered Bounded Queue & LLM Judge**: Calls are scored by deterministic risk and processed by `N` workers over a bounded `asyncio.PriorityQueue`. All LLM/hybrid rules (`R05`–`R12`, plus uncertain `R04`) are evaluated in one `temperature=0` request with untrusted-data delimiter escaping (`I8`). Any missing rule, invalid turn index, non-matching quote, timeout, 429 exhaustion, budget exhaustion, or missing `GROQ_API_KEY` fails closed to `NEEDS_REVIEW` (`I1`).
5. **Aggregate & Persist**: `aggregate()` enforces `VIOLATION > NEEDS_REVIEW > PASS` (`I3`) and prevents LLM outputs from ever downgrading code violations (`I2`). Results are stored idempotently by `(call_id, input_hash, policy_version, model, prompt_version)` (`I5`), with retryable outage `NEEDS_REVIEW` results superseded upon recovery while preserving history and appending to a hash-chained `audit_log`.
6. **Live Mode**: `POST /sessions`, `POST /sessions/{id}/turns`, and `POST /sessions/{id}/close` evaluate proposed agent turns synchronously against code + bounded-timeout LLM checks returning `allow`, `block`, or `escalate` (timeouts return `escalate`, never `allow`), while handling duplicate and out-of-order turns safely.

## One-Command Execution Routine

Run the end-to-end containerized pipeline on the sample evaluation dataset (`data/sample/dev.calls.jsonl` and `heldout.calls.jsonl`, 200 calls) within a `< 3 min` ceiling (`DEMO_DEADLINE_SECONDS=90` default):

```bash
# Single command (builds Docker image with locked dependencies and runs end-to-end demo)
make run
```

Without `make` (Linux/macOS/CI container runtime), run the exact Docker command directly:

```bash
mkdir -p reports && docker build -t voice-guard:latest . && docker run --rm -e GROQ_API_KEY -e GROQ_MODEL -e DEMO_GROQ_CALLS -e DEMO_DEADLINE_SECONDS -v "$(pwd)/reports:/app/reports" voice-guard:latest python -m voice_guard.demo
```

In a local frozen `uv` environment without Docker:

```bash
uv run python -m voice_guard.demo
```

**What the routine executes:**
1. Runs deterministic code checks (`R01`–`R04`) on all `200` sample calls.
2. Runs a bounded Groq judge slice (`DEMO_GROQ_CALLS=4` when `GROQ_API_KEY` is provided at runtime only); unjudged calls fail closed to `NEEDS_REVIEW` unless code checks already detected a violation.
3. Executes the invariant verification test suite (`pytest tests/invariants -q`).
4. Prints the JSON run summary and writes [demo_summary.json](reports/demo_summary.json), [demo_report.json](reports/demo_report.json), and [demo_report.md](reports/demo_report.md) (observed locally in `4.953 s` with `GROQ_API_KEY` unset; cold Docker build was not executed on this Windows host).

### Additional Run, Evaluation & CLI Commands

```bash
# Install exact locked dependencies
make setup

# Lint, strict typecheck, and full test suite
uv run ruff check src tests benchmarks
uv run mypy --strict src tests benchmarks
uv run pytest

# Run resumable evaluation across dev, heldout, and data/adversarial/
make eval

# Run 100,000-call simulated pipeline benchmark + worker sweep + capacity calculator
make bench

# CLI & live server utilities
uv run voice-guard generate --out data/generated --count 200 --seed 42
uv run voice-guard audit data/sample/dev.calls.jsonl --db voice_guard.db
uv run voice-guard report --db voice_guard.db --format markdown
uv run voice-guard verify --db voice_guard.db
uv run voice-guard serve --host 0.0.0.0 --port 8000
uv run python -m voice_guard.api.redteam --max-calls 8 --max-turns 6
```

## Strict Dependency Pinning & Build Reproducibility

All runtime, development, and container build layers are pinned for reproducible initialization:

- **Python & Package Pins ([pyproject.toml](pyproject.toml)):** `requires-python = "==3.12.*"` with exact `==` versions for runtime dependencies (`fastapi==0.115.8`, `httpx==0.28.1`, `pydantic==2.10.6`, `pydantic-settings==2.7.1`, `pyyaml==6.0.2`, `tzdata==2025.1`, `uvicorn==0.34.0`) and verification dependencies (`hypothesis==6.125.3`, `mypy==1.15.0`, `pytest==8.3.4`, `pytest-asyncio==0.25.3`, `pytest-cov==6.0.0`, `ruff==0.9.6`, `types-pyyaml==6.0.12.20241230`).
- **Frozen Lockfile ([uv.lock](uv.lock)):** Full transitive dependency graph installed via `uv sync --frozen` both locally (`make setup`) and inside the container builder stage.
- **Digest-Pinned Container ([Dockerfile](Dockerfile)):** Multi-stage build using immutable SHA-256 base digests (`ghcr.io/astral-sh/uv:0.12.24@sha256:3af4716e991d6956a41e573eab705d0ee08500cd829ed30293eb8472f372c65a` and `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`), bytecode compilation, non-root `voiceguard` user, and `HEALTHCHECK`.

## Configuration

See [config.py](src/voice_guard/config.py) and [policies/recovery_in.yaml](policies/recovery_in.yaml).

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | `""` | Groq API key (passed at runtime only; missing key fails closed to `NEEDS_REVIEW`) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat completions model |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible Groq endpoint |
| `VOICE_GUARD_DB_PATH` | `voice_guard.db` | SQLite storage path (WAL mode) |
| `VOICE_GUARD_API_KEY` | `""` | Required `X-API-Key` / `Bearer` token for FastAPI endpoints |
| `VOICE_GUARD_API_MAX_REQUEST_BYTES` | `2000000` | HTTP request payload ceiling (`413` above limit) |
| `VOICE_GUARD_LIVE_TURN_TIMEOUT_SECONDS` | `2.0` | Live turn LLM timeout before returning `escalate` |
| `VOICE_GUARD_LLM_TIMEOUT_SECONDS` | `15.0` | Per-request Groq HTTP timeout |
| `VOICE_GUARD_LLM_MAX_RETRIES` | `2` | Bounded retries with jitter / `Retry-After` |
| `VOICE_GUARD_LLM_RPM` / `TPM` / `RPD` / `TPD` | `30` / `8000` / `1000` / `200000` | Sliding-window request and token budgets |
| `VOICE_GUARD_MAX_CONCURRENCY` | `16` | Default async worker pool size |
| `DEMO_GROQ_CALLS` / `DEMO_DEADLINE_SECONDS` | `4` / `90` | Bounded `make run` Groq slice and global deadline |

## Empirical Proof via Invariant Verification

Automated invariant, property-based, metamorphic, and adversarial suites verify compliance boundaries (`R01`–`R04`), idempotent zero-duplicate storage, crash recovery, tamper detection, and fail-closed gating:

- **Test & Coverage Run:** `uv run pytest --cov=voice_guard --cov-report=term-missing` -> `140 passed in 15.82s` (`93%` statement coverage over `3,284` statements); `uv run ruff check src tests benchmarks` clean; `uv run mypy --strict src tests benchmarks` clean (`79` files).
- **Sample Evaluation ([eval_report.md](reports/eval_report.md)):** With `GROQ_API_KEY` unset (`mode=groq_unconfigured_fail_closed`), `R01`–`R04` achieved `1.000` precision and recall on `dev` (`n=120`) and `heldout` (`n=80`) with `0.0000` overall false-pass rate (`0/68` on `dev`, 95% Wilson CI `[0.0000, 0.0535]`; `0/44` on `heldout`, 95% Wilson CI `[0.0000, 0.0803]`).
- **Simulated 100k Benchmark ([bench_report.md](reports/bench_report.md)):** `SIMULATED (FakeLLMClient)` completed `100,000` calls in `174.085 s` (`574.43 calls/s`, `p50/p95/p99 = 0.276 / 0.649 / 1.457 ms`, `1064.47 MiB` peak RSS).

| Invariant / Proof | Guarantee | Test File(s) |
| --- | --- | --- |
| `I1` Fail closed | `PASS` only when all enabled rules run and succeed; errors/timeouts/missing key give `NEEDS_REVIEW` | [test_i1_fail_closed.py](tests/invariants/test_i1_fail_closed.py), [test_aggregate_properties.py](tests/invariants/test_aggregate_properties.py) |
| `I2` Code dominance | LLM cannot remove or downgrade a violation found by code | [test_i2_code_dominance.py](tests/invariants/test_i2_code_dominance.py), [test_aggregate_properties.py](tests/invariants/test_aggregate_properties.py) |
| `I3` Severity order | `VIOLATION > NEEDS_REVIEW > PASS`; call verdict is the maximum over rule results | [test_i3_severity_order.py](tests/invariants/test_i3_severity_order.py), [test_aggregate_properties.py](tests/invariants/test_aggregate_properties.py) |
| `I4` Evidence cited | Every `VIOLATION` cites `rule_id` plus `turn_indexes` or `metadata_fields` | [test_i4_evidence_required.py](tests/invariants/test_i4_evidence_required.py) |
| `I5` Idempotent | Auditing the same input twice stores one active result; outage `NEEDS_REVIEW` is retryable with history kept | [test_i5_idempotent.py](tests/invariants/test_i5_idempotent.py) |
| `I6` Conservation | `calls received = pass + violation + needs_review + rejected` | [test_i6_conservation.py](tests/invariants/test_i6_conservation.py) |
| `I7` Order independent | Shuffling the input batch does not change any verdict | [test_i7_order_independent.py](tests/invariants/test_i7_order_independent.py), [test_checks_properties.py](tests/invariants/test_checks_properties.py) |
| `I8` Untrusted transcript | Delimited JSON with escaped look-alikes; transcript never changes instructions | [test_i8_untrusted_transcript.py](tests/invariants/test_i8_untrusted_transcript.py), [test_prompt_injection.py](tests/adversarial/test_prompt_injection.py) |
| Crash-resume & tamper | Mid-batch kill resumes without duplicates/loss; hash-chain detects edits & deletions | [test_crash_resume_and_tamper.py](tests/invariants/test_crash_resume_and_tamper.py) |
| Metamorphic & adversarial | Name, matching-amount, allowed-hour date, and small-talk changes preserve code verdicts; Unicode/R02 regressions guarded | [test_metamorphic.py](tests/invariants/test_metamorphic.py), [test_security_regressions.py](tests/adversarial/test_security_regressions.py) |

## Limitations

- **Transcript-only input**: Audits text transcripts and structured metadata, not raw audio waveforms, tone/prosody, or acoustic interruptions.
- **Simulated benchmark**: `make bench` measures 100,000 calls against `SimulatedBenchLLMClient` (labeled `SIMULATED (FakeLLMClient)`); real Groq throughput depends on upstream tier RPM/TPM/RPD limits and network latency.
- **Unconfigured LLM mode**: Without `GROQ_API_KEY`, LLM-dependent rules (`R05`–`R12` and uncertain `R04`) fail closed to `NEEDS_REVIEW`, while deterministic code rules (`R01`–`R04`) remain fully active.
- **Hand-authored adversarial suite (`data/adversarial/`)**: Contains `34` hand-authored calls (`adversarial_calls.jsonl` / `adversarial_labels.jsonl`); a live Groq run (`reports/adversarial_report.md`) scored `27/34` passed (`1` false pass `ADV-021`, `3` `429` rate-limit `NEEDS_REVIEW`, `3` multi-rule LLM misses).
