"""Deterministic transcript noise injection (typos, ASR artifacts, interruptions)."""

import random
from typing import Literal

NoiseKind = Literal["clean", "typos", "asr_artifacts", "interruptions"]

_ASR_FILLERS: tuple[str, ...] = ("uh ", "um ", "[inaudible] ", "you know, ")
_INTERRUPTION_PREFIXES: tuple[str, ...] = ("[crosstalk] ", "-- sorry, ", "wait -- ")


def apply_noise(
    text: str,
    noise: NoiseKind,
    rng: random.Random,
    *,
    preserve_numbers: bool = True,
) -> str:
    """Apply deterministic noise to an utterance while keeping semantic tokens intact."""
    if noise == "clean" or not text.strip():
        return text

    if noise == "asr_artifacts":
        filler = rng.choice(_ASR_FILLERS)
        if rng.random() < 0.5:
            return f"{filler}{text}"
        return text.replace(", ", ", uh, ", 1)

    if noise == "interruptions":
        if rng.random() < 0.6:
            prefix = rng.choice(_INTERRUPTION_PREFIXES)
            return f"{prefix}{text}"
        return f"{text} --"

    # noise == "typos": swap two adjacent lowercase letters in one non-numeric, long word.
    words = text.split(" ")
    candidate_indexes = [
        idx
        for idx, word in enumerate(words)
        if len(word) >= 6
        and word.isalpha()
        and word.islower()
        and (
            not preserve_numbers
            or word
            not in {
                "lakh",
                "lakhs",
                "crore",
                "crores",
                "thousand",
                "rupees",
                "password",
                "otp",
                "pin",
                "cvv",
            }
        )
    ]
    if not candidate_indexes:
        return text
    chosen_idx = rng.choice(candidate_indexes)
    word = words[chosen_idx]
    pos = rng.randint(1, len(word) - 3)
    mutated = f"{word[:pos]}{word[pos + 1]}{word[pos]}{word[pos + 2:]}"
    words[chosen_idx] = mutated
    return " ".join(words)
