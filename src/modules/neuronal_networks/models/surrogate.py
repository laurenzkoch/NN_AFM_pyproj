"""Composition and prediction of the channel-wise surrogate model."""

from dataclasses import dataclass

import torch
from torch import Tensor

from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.mlp import MLP


@dataclass
class SubSurrogateModel:
    mlp: MLP
    cnn_autoencoder: Conv3dAutoencoder | None = None


class SurrogateModel:
    def __init__(self, submodels: list[SubSurrogateModel]) -> None:
        self.submodels = submodels

    @torch.no_grad()
    def get_prediction(self, geo_tensor: Tensor) -> Tensor:
        map_predictions: list[Tensor] = []

        for idx, sub_model in enumerate(self.submodels):
            prediction = sub_model.mlp(geo_tensor)

            if sub_model.cnn_autoencoder is not None:
                assert isinstance(
                    sub_model.cnn_autoencoder,
                    Conv3dAutoencoder,
                )
                prediction = sub_model.cnn_autoencoder.decode(prediction)

            map_predictions.append(prediction)

        return torch.cat(map_predictions, dim=-1)