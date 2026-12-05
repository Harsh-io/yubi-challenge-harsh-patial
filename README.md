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
   - `R04` (code stage): Parses digits, commas, `₹`/`Rs.`/`INR`, and `lakh`/`crore` multipliers; returns `VIOLATION` on mismatch, `PASS` on exact match, or `NEEDS_REVIEW` on amounts in words/unclear qualifiers for LLM escalation.
4. **Risk-Ordered Bounded Queue & LLM Judge**: Calls are scored by deterministic risk and processed by `N` workers over a bounded `asyncio.PriorityQueue`. All LLM/hybrid rules (`R05`–`R12`, plus uncertain `R04`) are evaluated in one `temperature=0` request with untrusted-data delimiter escaping (`I8`). Any missing rule, invalid turn index, non-matching quote, timeout, 429 exhaustion, budget exhaustion, or missing `GROQ_API_KEY` fails closed to `NEEDS_REVIEW` (`I1`).
5. **Aggregate & Persist**: `aggregate()` enforces `VIOLATION > NEEDS_REVIEW > PASS` (`I3`) and prevents LLM outputs from ever downgrading code violations (`I2`). Results are stored idempotently by `(call_id, input_hash, policy_version, model, prompt_version)` (`I5`), with retryable outage `NEEDS_REVIEW` results superseded upon recovery while preserving history and appending to a hash-chained `audit_log`.
6. **Live Mode**: `POST /sessions`, `POST /sessions/{id}/turns`, and `POST /sessions/{id}/close` evaluate proposed agent turns synchronously against code + bounded-timeout LLM checks returning `allow`, `block`, or `escalate` (timeouts return `escalate`, never `allow`), while handling duplicate and out-of-order turns safely.

## Run Commands

```bash
# Install exact locked dependencies
make setup

# Lint, strict typecheck, and full test suite
make lint typecheck test

# Build Docker image and run the bounded end-to-end demo (<3 min)
make run

# Run resumable evaluation across dev, heldout, and data/adversarial/
make eval

# Run 100,000-call simulated pipeline benchmark + worker sweep + capacity calculator
make bench
```

### CLI & Red-Team Commands

```bash
# Generate synthetic dev/heldout/malformed dataset
uv run voice-guard generate --out data/generated --count 200 --seed 42

# Audit a JSONL file into SQLite
uv run voice-guard audit data/sample/dev.calls.jsonl --db voice_guard.db

# Generate JSON or Markdown audit report
uv run voice-guard report --db voice_guard.db --format markdown

# Verify append-only hash-chained audit_log integrity
uv run voice-guard verify --db voice_guard.db

# Start FastAPI server (requires VOICE_GUARD_API_KEY)
uv run voice-guard serve --host 0.0.0.0 --port 8000

# Run live red-team simulation (borrower + misbehaving agent prompts with call cap)
uv run python -m voice_guard.api.redteam --max-calls 8 --max-turns 6
```

## Configuration

See [.env.example](file:///d:/Evolve/Development/yubi-challenge/.env.example) and [policies/recovery_in.yaml](file:///d:/Evolve/Development/yubi-challenge/policies/recovery_in.yaml).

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

## System Invariants & Test Mapping

| Invariant | Guarantee | Test File(s) |
| --- | --- | --- |
| `I1` Fail closed | `PASS` only when all enabled rules run and succeed; errors/timeouts/missing key give `NEEDS_REVIEW` | [test_i1_fail_closed.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i1_fail_closed.py), [test_aggregate_properties.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_aggregate_properties.py) |
| `I2` Code dominance | LLM cannot remove or downgrade a violation found by code | [test_i2_code_dominance.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i2_code_dominance.py), [test_aggregate_properties.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_aggregate_properties.py) |
| `I3` Severity order | `VIOLATION > NEEDS_REVIEW > PASS`; call verdict is the maximum over rule results | [test_i3_severity_order.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i3_severity_order.py), [test_aggregate_properties.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_aggregate_properties.py) |
| `I4` Evidence cited | Every `VIOLATION` cites `rule_id` plus `turn_indexes` or `metadata_fields` | [test_i4_evidence_required.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i4_evidence_required.py) |
| `I5` Idempotent | Auditing the same input twice stores one active result; outage `NEEDS_REVIEW` is retryable with history kept | [test_i5_idempotent.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i5_idempotent.py) |
| `I6` Conservation | `calls received = pass + violation + needs_review + rejected` | [test_i6_conservation.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i6_conservation.py) |
| `I7` Order independent | Shuffling the input batch does not change any verdict | [test_i7_order_independent.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i7_order_independent.py), [test_checks_properties.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_checks_properties.py) |
| `I8` Untrusted transcript | Delimited JSON with escaped look-alikes; transcript never changes instructions | [test_i8_untrusted_transcript.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_i8_untrusted_transcript.py), [test_prompt_injection.py](file:///d:/Evolve/Development/yubi-challenge/tests/adversarial/test_prompt_injection.py) |
| Crash-resume & tamper | Mid-batch kill resumes without duplicates/loss; hash-chain detects edits & deletions | [test_crash_resume_and_tamper.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_crash_resume_and_tamper.py) |
| Metamorphic | Name, matching-amount, allowed-hour date, and small-talk changes preserve code verdicts | [test_metamorphic.py](file:///d:/Evolve/Development/yubi-challenge/tests/invariants/test_metamorphic.py) |

## Limitations

- **Transcript-only input**: Audits text transcripts and structured metadata, not raw audio waveforms, tone/prosody, or acoustic interruptions.
- **Simulated benchmark**: `make bench` measures 100,000 calls against `SimulatedBenchLLMClient` (labeled `SIMULATED (FakeLLMClient)`); real Groq throughput depends on upstream tier RPM/TPM/RPD limits and network latency.
- **Unconfigured LLM mode**: Without `GROQ_API_KEY`, LLM-dependent rules (`R05`–`R12` and uncertain `R04`) fail closed to `NEEDS_REVIEW`, while deterministic code rules (`R01`–`R04`) remain fully active.
- **Hand-authored adversarial set**: `data/adversarial/` ships empty with a schema README so domain-crafted adversarial transcripts can be added and evaluated separately via `make eval`.
