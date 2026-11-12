from dataclasses import dataclass

import torch
from torch import Tensor

from modules.neuronal_networks.data.tensors import MachineDataTensor
from src.modules.neuronal_networks.model_data_io.model_io import JSONValue
from src.modules.neuronal_networks.models.surrogate import SurrogateModel


@dataclass(frozen=True)
class R2Report:
    mean: float | None
    per_channel: tuple[float | None, ...]


def _checked_pairs(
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
    reference, prediction = _checked_pairs(y_true, y_pred)
    residual: Tensor = (reference - prediction).square().sum(dim=0)
    total: Tensor = (
        (reference - reference.mean(dim=0)).square().sum(dim=0)
    )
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
    reference, prediction = _checked_pairs(y_true, y_pred)

    return float(
        (reference - prediction).square().mean().item()
    )


@torch.no_grad()
def evaluate_surrogate(
        model: SurrogateModel,
        data: MachineDataTensor,
        denominator: Tensor,
) -> dict[str, JSONValue]:
    for part in model.submodels:
        part.mlp.eval()
        if part.cnn_autoencoder is not None:
            part.cnn_autoencoder.eval()
    prediction = model.get_prediction(data.geometry_tensor)
    reference, predicted = _checked_pairs(data.map_tensor, prediction)
    scale = denominator.to(reference.device).double()
    errors = (predicted - reference) * scale
    r2 = calc_r_squared_report(reference, predicted)
    return {
        "mse_normalized": float(
            (predicted - reference).square().mean().item()
        ),
        "r2_mean": r2.mean,
        "r2_per_channel": list(r2.per_channel),
        "mae_physical_per_channel": errors.abs().mean(dim=0).tolist(),
        "mse_physical_per_channel": errors.square().mean(dim=0).tolist(),
        "points_per_channel": reference.shape[0],
    }
