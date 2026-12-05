# Submission: voice-guard

**Problem Number & Title:** 4. AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Harsh Patial  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11406  
**GitHub Repository Link:** https://github.com/Harsh-io/yubi-challenge-harsh-patial  
**Target Commit Hash:** `99da95f`

## 1. Problem Definition
India loan-recovery agents must obey RBI rules covering calling hours, daily attempts, DNC requests, balances, threats, and PII disclosure. Deterministic checks verify objective rules cheaply, while nuanced coercion needs an LLM judge carrying latency, outage, rate-limit, and prompt-injection risks. Verifiers must fail closed on outages, preserve deterministic dominance, guarantee idempotency, and detect tampering.

## 2. Solution Approach with Use Case
Operators audit calls via CLI or gate live turns via FastAPI:
1. **Validate:** Parse `policies/recovery_in.yaml` (12 rules: `R01`–`R03` code, `R04`–`R05` hybrid, `R06`–`R12` LLM) and `CallRecord` schemas.
2. **Prioritize & Preload:** Score risk (`engine/risk.py`) and preload batch `R02` history (`storage/sqlite.py`).
3. **Evaluate & Gate:** Run code checks (`r01_window`–`r04_amount`), then the fail-closed Groq judge (`llm/judge.py`) with token-bucket limiting and caching. Live turns (`POST /sessions/{id}/turns`) return `allow`, `block`, or `escalate` on timeouts.
4. **Persist & Verify:** Commit to SQLite WAL with a SHA-256 chain checked via `voice-guard verify`.

**Trade-off:** Judging calls after code violations (`run_llm_on_code_violation`) trades tokens for complete telemetry.

## 3. User Interface Design
- **CLI:** `voice-guard` (`generate`, `audit`, `report`, `verify`, `serve`), `voice_guard.eval`, `benchmarks/run_bench.py`, `voice_guard.demo`, `voice_guard.api.redteam`.
- **FastAPI (`app.py`):** API-key authenticated `POST` (`/audit`, `/audit/batch`, `/sessions`, `/sessions/{id}/turns`, `/sessions/{id}/close`) and `GET` (`/results/{call_id}`, `/review-queue`, `/metrics`, `/health`), enforcing `413` limits and masked logs.

## 4. System Architecture & Technical Approach
Verdicts satisfy `PASS < NEEDS_REVIEW < VIOLATION` with call verdict `V = max(r_i)` (`domain/verdict.py`); errors yield `NEEDS_REVIEW`.
- **Concurrency:** `AuditPipeline` (`engine/pipeline.py`) runs `N` workers over a bounded `asyncio.PriorityQueue`, prioritizing risky calls under tight budgets.
- **Storage:** `SQLiteAuditRepository` uses WAL mode, batched commits (`save_audit_batch`), `audit_result_history`, and SHA-256 chained `audit_log`.
- **Isolation:** `llm/prompt.py` wraps transcripts in `<<<VOICE_GUARD_UNTRUSTED_TRANSCRIPT_JSON>>>`, escapes `<`/`>` and sentinels, and verifies cited turns/quotes.

## 5. Invariants, Concurrency & Edge Conditions
Verified in `tests/invariants/test_i1_*.py`–`test_i8_*.py`:
- **I1 Fail Closed:** Outages, missing keys, timeouts, `429`, or schema errors emit `NEEDS_REVIEW`.
- **I2 Code Dominance:** LLM outputs never downgrade code violations.
- **I3 Severity Order:** `VIOLATION > NEEDS_REVIEW > PASS`.
- **I4 Evidence Cited:** Violations cite `rule_id` and `turn_indexes` or `metadata_fields`.
- **I5 Idempotency:** `UNIQUE(call_id, input_hash, policy_version, model, prompt_version)` deduplicates rows; outage `NEEDS_REVIEW` rows supersede with history kept.
- **I6 Conservation:** `received = passed + violation + needs_review + rejected`.
- **I7 Order Independence:** Batch `R02` preloading and `(started_at, call_id, input_hash)` tie-breaking enforce determinism.
- **I8 Untrusted Input:** Prompt injections cannot forge verdicts.

Edge tests verify crash-resume, tamper/deletion detection, duplicate/out-of-order turns, oversized payloads, and metamorphic invariance.

## 6. Empirical Benchmarks & Performance Metrics
- **Checks:** `ruff check` passed; `mypy --strict` passed (`79` files); `pytest` passed (`133 passed in 12.62s`).
- **Eval (`voice_guard.eval`, `GROQ_API_KEY` unset -> `mode=groq_unconfigured_fail_closed`):** `dev` (`n=120`): `PASS=0`, `VIOLATION=27`, `NEEDS_REVIEW=93`, false-pass `0.0000` (`0/68`, CI `[0.0000, 0.0535]`); `heldout` (`n=80`): `PASS=0`, `VIOLATION=21`, `NEEDS_REVIEW=59`, false-pass `0.0000` (`0/44`, CI `[0.0000, 0.0803]`). `R01`–`R04` hit `1.000` precision/recall; `R05`–`R12` emitted `NEEDS_REVIEW=1.000`.
- **100k Bench (`benchmarks/run_bench.py`, SIMULATED `FakeLLMClient`, Windows 11, 16 CPUs, seed `42`, `16w`, `0ms`, `2%` error):** `100,000` calls in `174.085s` (`574.43/s`), `p50/p95/p99` `0.276/0.649/1.457 ms`, `1064.47 MiB` RSS (`PASS=88,459`, `VIOLATION=9,772`, `NEEDS_REVIEW=1,769`). Sweep (`1k`, `1ms`): `1w=439.30/s`, `4w=313.27/s`, `8w=1,221.14/s`, `16w=1,209.79/s`, `32w=1,322.79/s`.
- **Capacity (100k/day, 11h window, 2.5x peak, `372.465` sim tokens/call):** `379 RPM`, `141,086 TPM`, `37,246,500 TPD`, `4` workers.

## 7. Trade-Off Analysis & Scalability Limits
SQLite WAL trades sharded writes for zero-ops local ACID determinism. Regex plus LLM checks allow YAML policy updates without retraining, while unparsed textual phrasings fall back to LLM review.

**10x Scale (1M/day):** Peak demand (~`1.41M TPM` at `2.5x`) exceeds Groq quotas and SQLite write locks. **Remediation:** Shard hash chains on PostgreSQL, queue via Kafka, and pool multiple LLM providers or vLLM.

## 8. AI Assistance Audit Log (Mandatory)
AI tools scaffolded modules, tests, and benchmarks. Two concrete bugs were caught and fixed:
1. **`R02` Duplicate `call_id` Bypass:** `call_attempts` used `call_id TEXT PRIMARY KEY` with `INSERT OR IGNORE`, letting reused `call_id` calls evade `3/day` caps and `PASS`. Fixed via `UNIQUE(call_id, started_at, input_hash)` migration and empty-hash deduplication.
2. **100k Commit & Profiler Bug:** `tracemalloc` over 100k calls plus a stray `_flush_locked()` in `save_audit()` caused 2,105 commits per 2,100 calls (>180s). Removing that flush and measuring RSS via `K32GetProcessMemoryInfo`/`resource.getrusage` eliminated those extra commits.
