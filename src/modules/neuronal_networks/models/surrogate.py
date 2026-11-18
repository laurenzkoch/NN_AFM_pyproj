"""Composition and prediction of the channel-wise surrogate model."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from src.config.config_mcad_parameters import AXIS_LIST
from src.modules.neuronal_networks.data.pointwise import (
    DEFAULT_POINT_BATCH_SIZE,
    POINT_FEATURE_NAMES,
    MapAxes,
    combine_point_inputs,
    operating_point_grid,
)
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
    def __init__(
        self,
        submodels: list[SubSurrogateModel],
        *,
        pointwise: bool = False,
    ) -> None:
        if pointwise and (
            not submodels
            or any(
                part.cnn_autoencoder is not None
                or part.mlp.num_input_neurons != len(POINT_FEATURE_NAMES)
                or part.mlp.output_dims != (1,)
                for part in submodels
            )
        ):
            raise ValueError(
                "A pointwise surrogate requires scalar MLPs "
                "with the configured point features."
            )

        self.submodels: list[SubSurrogateModel] = submodels
        self.pointwise: bool = pointwise

    def _predict_channels(self, inputs: Tensor) -> Tensor:
        def predictions() -> Iterator[Tensor]:
            for part in self.submodels:
                prediction: Tensor = part.mlp(inputs)

                if part.cnn_autoencoder is not None:
                    prediction = part.cnn_autoencoder.decode(prediction)

                yield prediction
                del prediction

        return assemble_channels(
            predictions(),
            channel_count=len(self.submodels),
        )

    @torch.no_grad()
    def get_prediction(self, geo_tensor: Tensor) -> Tensor:
        """Predict maps from geometry alone."""
        if self.pointwise:
            raise ValueError(
                "Pointwise prediction requires operating points. "
                "Use predict_points() or predict_grid()."
            )

        return self._predict_channels(geo_tensor)

    @torch.no_grad()
    def predict_points(
        self,
        geometry: Tensor,
        operating_points: Tensor,
    ) -> Tensor:
        """Predict normalized values for pairs of geometry and operating point."""
        if not self.pointwise:
            raise ValueError("predict_points() requires a pointwise surrogate.")

        inputs: Tensor = combine_point_inputs(geometry, operating_points)
        return self._predict_channels(inputs)

    @torch.no_grad()
    def predict_grid(
        self,
        geometry: Tensor,
        map_axes: MapAxes,
        *,
        batch_size: int = DEFAULT_POINT_BATCH_SIZE,
    ) -> Tensor:
        """Evaluate pointwise predictions on the map grid in bounded batches."""
        if not self.pointwise:
            raise ValueError("predict_grid() requires a pointwise surrogate.")

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Point batch size must be a positive integer.")

        if geometry.ndim != 2 or geometry.shape[0] == 0:
            raise ValueError("Expected a nonempty geometry matrix.")

        grid: Tensor = operating_point_grid(
            map_axes,
            dtype=geometry.dtype,
            device=geometry.device,
        )
        axis_shape: tuple[int, ...] = tuple(len(map_axes[name]) for name in AXIS_LIST)

        machine_count: int = geometry.shape[0]
        points_per_machine: int = grid.shape[0]
        total_points: int = machine_count * points_per_machine
        channel_count: int = len(self.submodels)
        flat_prediction: Tensor = geometry.new_empty((total_points, channel_count))

        for start in range(0, total_points, batch_size):
            stop: int = min(start + batch_size, total_points)
            indices: Tensor = torch.arange(
                start,
                stop,
                dtype=torch.long,
                device=geometry.device,
            )
            batch_prediction: Tensor = self.predict_points(
                geometry[indices // points_per_machine],
                grid[indices % points_per_machine],
            )
            flat_prediction[start:stop].copy_(batch_prediction)
            del batch_prediction

        return flat_prediction.reshape(
            machine_count,
            *axis_shape,
            channel_count,
        )
