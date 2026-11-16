"""Evaluate surrogate predictions in normalized and physical units."""

import torch
from torch import Tensor

from src.modules.data_management.json_types import JSONValue
from src.modules.neuronal_networks.data.tensors import MachineDataTensor
from src.modules.neuronal_networks.evaluation.metrics import (
    calc_r_squared_report,
    checked_pairs,
)
from src.modules.neuronal_networks.models.surrogate import SurrogateModel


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
    reference, predicted = checked_pairs(data.map_tensor, prediction)
    scale = denominator.to(reference.device).double()
    errors = (predicted - reference) * scale
    r2 = calc_r_squared_report(reference, predicted)
    return {
        "mse_normalized": float((predicted - reference).square().mean().item()),
        "r2_mean": r2.mean,
        "r2_per_channel": list(r2.per_channel),
        "mae_physical_per_channel": errors.abs().mean(dim=0).tolist(),
        "mse_physical_per_channel": errors.square().mean(dim=0).tolist(),
        "points_per_channel": reference.shape[0],
    }
