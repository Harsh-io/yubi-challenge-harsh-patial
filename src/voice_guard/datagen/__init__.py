"""Synthetic transcript and adversarial scenario generator."""

from voice_guard.datagen.generator import (
    CallLabel,
    DatasetManifest,
    ExpectedViolation,
    format_indian_inr,
    format_lakh,
    generate_dataset,
    generate_malformed_records,
)
from voice_guard.datagen.noise import NoiseKind, apply_noise

__all__ = [
    "CallLabel",
    "DatasetManifest",
    "ExpectedViolation",
    "NoiseKind",
    "apply_noise",
    "format_indian_inr",
    "format_lakh",
    "generate_dataset",
    "generate_malformed_records",
]
