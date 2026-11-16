"""Composition and prediction of the channel-wise surrogate model."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.channel_output import (
    assemble_channels,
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
        def predictions() -> Iterator[Tensor]:
            for sub_model in self.submodels:
                prediction: Tensor = sub_model.mlp(geo_tensor)

                if sub_model.cnn_autoencoder is not None:
                    prediction = sub_model.cnn_autoencoder.decode(prediction)

                yield prediction
                del prediction

        return assemble_channels(
            predictions(),
            channel_count=len(self.submodels),
        )
