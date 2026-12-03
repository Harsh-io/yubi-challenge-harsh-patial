"""Command-line interface for voice-guard."""

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="voice-guard",
        description="Safety and invariant verification system for loan recovery voice agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("generate", "Generate synthetic loan recovery call transcripts."),
        ("audit", "Audit call transcripts against safety and compliance rules."),
        ("report", "Generate an audit summary report from stored results."),
        ("verify", "Verify system invariants and run self-checks."),
        ("serve", "Start the FastAPI audit service."),
    ):
        subparsers.add_parser(name, help=help_text)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the voice-guard CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    print(f"voice-guard {args.command}: not implemented yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
