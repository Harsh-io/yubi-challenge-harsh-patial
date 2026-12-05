# Hand-Authored Adversarial Split

Place hand-authored adversarial evaluation records in this directory as:

- `calls.jsonl`: `CallRecord` JSON lines (one call per line, matching `src/voice_guard/domain/models.py`).
- `labels.jsonl`: `CallLabel` JSON lines (matching `src/voice_guard/datagen/generator.py`).

When both files are present, `make eval` evaluates and reports this split separately in `reports/eval_report.md` and `reports/eval_report.json`.
