"""Stable identifiers and display names for supported model variants."""

from typing import Literal

type ModelVariant = Literal[
    "reference_map",
    "reference_point",
    "combi",
    "autoencoders",
]

MODEL_DISPLAY_NAMES: dict[ModelVariant, str] = {
    "reference_map": "Referenzmodell (Kennfeld)",
    "reference_point": "Referenzmodell (punktweise)",
    "combi": "Kombimodell",
    "autoencoders": "Autoencodercollection",
}


def checked_model_variant(value: object) -> ModelVariant:
    """Validate an identifier read from settings or saved metadata."""
    match value:
        case "reference_map":
            return "reference_map"
        case "reference_point":
            return "reference_point"
        case "combi":
            return "combi"
        case "autoencoders":
            return "autoencoders"
        case _:
            raise ValueError(f"Unknown model variant: {value!r}")


def model_display_name(variant: ModelVariant) -> str:
    """Return the common display name used in reports and logs."""
    return MODEL_DISPLAY_NAMES[variant]
