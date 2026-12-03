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
	uv run voice-guard generate --help
	uv run voice-guard audit --help
	uv run voice-guard report --help

bench:
	uv run voice-guard verify --help

eval:
	uv run voice-guard verify --help
