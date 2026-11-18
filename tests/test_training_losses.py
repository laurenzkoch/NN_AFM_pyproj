import pytest
import torch

from src.modules.neuronal_networks.training.losses import (
    TargetScale,
    relative_squared_loss,
)


def test_relative_loss_uses_physical_reference() -> None:
    scale = TargetScale(minimum=5.0, denominator=10.0)

    # Both normalized errors are 0.1, corresponding to 1 W.
    # The physical references are 5 W and 10 W.
    target = torch.tensor([0.0, 0.5], dtype=torch.float64)
    prediction = torch.tensor([0.1, 0.6], dtype=torch.float64)

    loss = relative_squared_loss(target, prediction, scale=scale)

    assert loss.item() == pytest.approx((0.2**2 + 0.1**2) / 2)


def test_relative_loss_at_zero_uses_fixed_floor_and_has_gradient() -> None:
    scale = TargetScale(minimum=0.0, denominator=1.0)
    target = torch.tensor([0.0], dtype=torch.float64)
    prediction = torch.tensor([1e-5], dtype=torch.float64, requires_grad=True)

    loss = relative_squared_loss(target, prediction, scale=scale)
    loss.backward()

    assert loss.item() == pytest.approx(100.0)
    assert prediction.grad is not None
    assert prediction.grad.item() == pytest.approx(2e7)
