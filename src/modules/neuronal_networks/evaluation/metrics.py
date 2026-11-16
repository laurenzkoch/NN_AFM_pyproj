"""Regression metrics for finite tensors with a final channel axis."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class R2Report:
    mean: float | None
    per_channel: tuple[float | None, ...]


def checked_pairs(
    y_true: Tensor,
    y_pred: Tensor,
) -> tuple[Tensor, Tensor]:
    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction/map_reference_validation shapes differ")
    if y_true.ndim < 2 or y_true.numel() == 0:
        raise ValueError("Expected nonempty data with a channel axis")
    if not torch.isfinite(y_true).all():
        raise ValueError("Nonfinite map_reference_validation")
    if not torch.isfinite(y_pred).all():
        raise ValueError("Nonfinite map_prediction_validation")
    return (
        y_true.reshape(-1, y_true.shape[-1]).double(),
        y_pred.reshape(-1, y_pred.shape[-1]).double(),
    )


def calc_r_squared_report(y_true: Tensor, y_pred: Tensor) -> R2Report:
    reference, prediction = checked_pairs(y_true, y_pred)
    residual: Tensor = (reference - prediction).square().sum(dim=0)
    total: Tensor = (reference - reference.mean(dim=0)).square().sum(dim=0)
    values: tuple[float | None, ...] = tuple(
        None if total[c].item() == 0 else float((1 - residual[c] / total[c]).item())
        for c in range(reference.shape[1])
    )

    defined_values: list[float] = []
    for value in values:
        if value is not None:
            defined_values.append(value)

    mean: float | None = (
        sum(defined_values) / len(values)
        if len(defined_values) == len(values)
        else None
    )
    return R2Report(mean=mean, per_channel=values)


def calc_r_squared(y_true: Tensor, y_pred: Tensor) -> float:
    report = calc_r_squared_report(y_true, y_pred)
    if report.mean is None:
        raise ValueError(
            "Overall R2 undefined: constant map_reference_validation channel"
        )
    return report.mean


def calc_mse(y_true: Tensor, y_pred: Tensor) -> float:
    reference, prediction = checked_pairs(y_true, y_pred)

    return float((reference - prediction).square().mean().item())
