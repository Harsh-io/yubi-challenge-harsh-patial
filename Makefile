.PHONY: setup lint typecheck test run bench eval

setup:
	uv sync --frozen

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src tests

test:
	uv run pytest

run:
	mkdir -p reports
	docker build -t voice-guard:latest .
	docker run --rm \
		-e GROQ_API_KEY \
		-e GROQ_MODEL \
		-e DEMO_GROQ_CALLS \
		-e DEMO_DEADLINE_SECONDS \
		-v "$(CURDIR)/reports:/app/reports" \
		voice-guard:latest \
		python -m voice_guard.demo

bench:
	uv run python benchmarks/run_bench.py

eval:
	uv run python -m voice_guard.eval
