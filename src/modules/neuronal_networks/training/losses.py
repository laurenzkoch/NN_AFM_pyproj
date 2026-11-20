"""Loss functions for normalized simulation targets."""

from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor

RELATIVE_ERROR_MIN_DENOMINATOR: float = 1e-2


@dataclass(frozen=True, slots=True)
class TargetScale:
    """Affine scaling used to recover a single physical output channel."""

    minimum: float
    denominator: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.minimum):
            raise ValueError("Target minimum must be finite.")

        if not math.isfinite(self.denominator) or self.denominator <= 0:
            raise ValueError("Target scale denominator must be finite and positive.")

    @classmethod
    def from_channel(
        cls,
        target_minimum: Tensor,
        target_denominator: Tensor,
        channel_index: int,
    ) -> TargetScale:
        return cls(
            minimum=float(target_minimum[channel_index].item()),
            denominator=float(target_denominator[channel_index].item()),
        )


def relative_squared_loss(
    target: Tensor,
    prediction: Tensor,
    *,
    scale: TargetScale,
) -> Tensor:
    """Return the mean squared relative error in physical units."""
    reference = target * scale.denominator + scale.minimum
    error = (prediction - target) * scale.denominator
    divisor = reference.abs().clamp_min(RELATIVE_ERROR_MIN_DENOMINATOR)

    return (error / divisor).square().mean()
