"""Deterministic machine-level training and validation split."""

import math

import torch
from torch import Tensor


def split_training_validation_indices(
    machine_count: int,
    *,
    validation_fraction: float = 0.2,
) -> tuple[Tensor, Tensor]:
    if machine_count < 5:
        raise ValueError(f"At least 5 complete machines required, got {machine_count}")

    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be finite and between 0 and 1.")

    validation_count: int = int(machine_count * validation_fraction)
    training_count: int = machine_count - validation_count

    if validation_count < 1 or training_count < 1:
        raise ValueError("Training and validation must both contain machines.")

    generator = torch.Generator().manual_seed(42)
    indices: Tensor = torch.randperm(
        machine_count,
        generator=generator,
    )

    return indices[:training_count], indices[training_count:]
