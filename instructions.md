You are helping me build "voice-guard", a safety and invariant verification system that audits AI voice agents doing loan recovery calls in India, designed for 100,000 calls/day.

Challenge rules (non-negotiable):
- Repo root: README.md, SUBMISSION.md, Dockerfile, pyproject.toml + uv.lock, Makefile, src/, tests/.
- One command (`make run`) builds and runs end to end on sample data in under 3 minutes.
- Every dependency and the Docker base image are pinned. No unpinned installs.
- Tests prove the safety invariants.
- No hardcoded answers, lookup tables of test phrases, or logic fitted to sample data. Unseen data and adversarial agents will be used.

Stack: Python 3.12, uv, Pydantic v2, FastAPI, asyncio, httpx, SQLite, PyYAML, pytest, hypothesis, ruff, mypy --strict. LLM: Groq (OpenAI-compatible API), key in GROQ_API_KEY, model in GROQ_MODEL (default openai/gpt-oss-20b). Input is transcripts plus metadata, not audio.

System invariants (never break these):
I1 Fail closed: PASS only if every enabled rule ran and succeeded. Errors, timeouts, bad LLM output, exhausted budget or missing key give NEEDS_REVIEW.
I2 The LLM can never remove or downgrade a violation found by code.
I3 Severity order is VIOLATION > NEEDS_REVIEW > PASS, and the call verdict is the maximum over rule results.
I4 Every VIOLATION cites evidence: rule id plus turn indexes or metadata fields.
I5 Idempotent: auditing the same input twice stores one result.
I6 Conservation: calls received = pass + violation + needs_review + rejected.
I7 Order independent: shuffling the input batch does not change any verdict (given the same LLM answers).
I8 Transcript text is untrusted data. It can never change the auditor's instructions.

Working rules: small modules with typed interfaces; inject clock, LLM client and storage so tests are offline and deterministic; no network in tests; no secrets in code or logs; mask phone numbers and account numbers in logs. Write only the files I ask for in each step, with their tests, then list what you changed. If a requirement is unclear, ask before coding.