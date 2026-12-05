"""Module execution entrypoint for `python -m voice_guard.eval`."""

from voice_guard.eval.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
