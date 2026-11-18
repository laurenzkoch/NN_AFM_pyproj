from __future__ import annotations

import copy
import random

import numpy as np
import optuna
import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.neuronal_networks.data.pointwise import (
    DEFAULT_POINT_BATCH_SIZE,
    POINT_FEATURE_NAMES,
    MapAxes,
)
from src.modules.neuronal_networks.data.tensors import (
    MachineDataTensor,
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkArchitecture,
    NetworkSearchSpace,
    NetworkType,
    checked_network_type,
)
from src.modules.neuronal_networks.training.losses import TargetScale
from src.modules.neuronal_networks.training.trainer import NNTrainer


class Objective:
    def __init__(
        self,
        data: TrainValidationTestDataTensors,
        trainer: NNTrainer,
        network_type: NetworkType,
        channel_index: int,
        search_space: NetworkSearchSpace,
        seed: int,
        trained_autoencoder: Conv3dAutoencoder | None = None,
        data_channel_index: int | None = None,
        *,
        point_batch_size: int | None = None,
    ) -> None:
        if network_type not in ("MLP", "CNN"):
            raise ValueError("network_type must be 'MLP' or 'CNN'.")

        if type(channel_index) is not int or not 0 <= channel_index < len(
            OUTPUT_NEURON_LIST
        ):
            raise ValueError("Invalid output channel index.")

        if network_type == "CNN" and trained_autoencoder is not None:
            raise ValueError("CNN optimization cannot receive a trained autoencoder.")

        if point_batch_size is not None and (
            network_type != "MLP" or trained_autoencoder is not None
        ):
            raise ValueError(
                "Pointwise optimization requires an MLP without a decoder."
            )

        self.point_batch_size: int | None = point_batch_size
        self.point_map_axes: MapAxes | None = (
            data.map_axes if point_batch_size is not None else None
        )

        selected_channel_index: int = (
            channel_index if data_channel_index is None else data_channel_index
        )

        if type(selected_channel_index) is not int or selected_channel_index < 0:
            raise ValueError("Invalid data channel index.")

        for split in (data.train, data.validation):
            if split.map_tensor.ndim != 5:
                raise ValueError("Expected a five-dimensional map tensor.")

            if (
                split.geometry_tensor.ndim != 2
                or split.geometry_tensor.shape[0] != split.map_tensor.shape[0]
            ):
                raise ValueError(
                    "Geometry and map tensors must describe the same machines."
                )

            if selected_channel_index >= split.map_tensor.shape[-1]:
                raise ValueError("Data channel index is out of range.")

        self.data_channel_index: int = selected_channel_index

        self._train_source: MachineDataTensor = MachineDataTensor(
            geometry_tensor=data.train.geometry_tensor.detach(),
            map_tensor=data.train.map_tensor[
                ...,
                selected_channel_index : selected_channel_index + 1,
            ].detach(),
        )

        self._validation_source: MachineDataTensor = MachineDataTensor(
            geometry_tensor=data.validation.geometry_tensor.detach(),
            map_tensor=data.validation.map_tensor[
                ...,
                selected_channel_index : selected_channel_index + 1,
            ]
            .detach()
            .contiguous(),
        )
        self.trainer: NNTrainer = trainer
        self.network_type: NetworkType = network_type
        self.channel_index: int = channel_index
        self.target_scale: TargetScale = TargetScale.from_channel(
            data.target_minimum,
            data.target_denominator,
            channel_index,
        )
        self.search_space: NetworkSearchSpace = search_space
        self.seed: int = seed

        self.trained_autoencoder: Conv3dAutoencoder | None = copy.deepcopy(
            trained_autoencoder
        )

        map_shape: tuple[int, ...] = tuple(data.train.map_tensor.shape[1:-1])

        if self.trained_autoencoder is not None:
            if self.trained_autoencoder.input_channels != 1:
                raise ValueError("The supplied CNN must process one output channel.")

            if tuple(self.trained_autoencoder.map_shape) != map_shape:
                raise ValueError("The supplied CNN has an incompatible map shape.")

            self.trained_autoencoder.eval()
            self.trained_autoencoder.requires_grad_(False)

            for parameter in self.trained_autoencoder.parameters():
                parameter.grad = None

    def __call__(self, trial: optuna.Trial) -> float:
        trial_seed: int = (self.seed + trial.number) % 2**32
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)

        layers: tuple[int, ...] = self._get_layer(trial)
        latent_dim: int | None = None

        if self.network_type == "CNN":
            latent_dim = trial.suggest_int(
                "latent_dim",
                self.search_space.min_latent_dim,
                self.search_space.max_latent_dim,
                step=self.search_space.latent_step,
            )

        architecture: NetworkArchitecture = NetworkArchitecture(
            network_type=checked_network_type(self.network_type),
            layers=layers,
            latent_dim=latent_dim,
            input_channels=1,
        )

        train_data: MachineDataTensor = MachineDataTensor(
            geometry_tensor=self._train_source.geometry_tensor,
            map_tensor=self._train_source.map_tensor,
        )

        validation_data: MachineDataTensor = MachineDataTensor(
            geometry_tensor=self._validation_source.geometry_tensor,
            map_tensor=self._validation_source.map_tensor,
        )
        map_shape: tuple[int, ...] = tuple(train_data.map_tensor.shape[1:-1])

        autoencoder: Conv3dAutoencoder | None = self.trained_autoencoder
        network: MLP | Conv3dAutoencoder

        if architecture.network_type == "CNN":
            if architecture.latent_dim is None:
                raise ValueError("A CNN requires a latent dimension.")

            network = Conv3dAutoencoder(
                input_channels=architecture.input_channels,
                features=architecture.layers,
                latent_dim=architecture.latent_dim,
                map_shape=map_shape,
            )
        else:
            input_count: int = train_data.geometry_tensor.shape[1]
            output_dims: tuple[int, ...] = (*map_shape, 1)

            if self.point_batch_size is not None:
                input_count = len(POINT_FEATURE_NAMES)
                output_dims = (1,)
            elif autoencoder is not None:
                output_dims = (autoencoder.latent_dim,)

            network = MLP(
                num_input_neurons=input_count,
                output_dims=output_dims,
                hidden_layer_neurons=architecture.layers,
            )

        self.trainer.start(
            neuronal_network=network,
            train_data=train_data,
            validation_data=validation_data,
            trained_autoencoder=autoencoder,
            target_scale=self.target_scale,
            point_map_axes=self.point_map_axes,
            point_batch_size=(
                DEFAULT_POINT_BATCH_SIZE
                if self.point_batch_size is None
                else self.point_batch_size
            ),
        )

        validation_loss: float = float(self.trainer.best_validation_loss)

        if not np.isfinite(validation_loss):
            raise FloatingPointError("The trial produced a non-finite validation loss.")

        trial.set_user_attr(
            "architecture",
            {
                "network_type": architecture.network_type,
                "layers": list(architecture.layers),
                "latent_dim": architecture.latent_dim,
                "input_channels": architecture.input_channels,
            },
        )
        trial.set_user_attr("channel_index", self.channel_index)
        loss_scope: str = "full_map"
        if self.point_batch_size is not None:
            loss_scope = "all_operating_points"
        elif autoencoder is not None:
            loss_scope = "small_map"

        trial.set_user_attr("loss_scope", loss_scope)

        return validation_loss

    def _get_layer(self, trial: optuna.Trial) -> tuple[int, ...]:

        choices: tuple[int, ...] = self.search_space.unit_choices()

        if self.network_type == "MLP":
            count: int = trial.suggest_int(
                "n_layers",
                1,
                self.search_space.max_num_layers,
            )

            return tuple(
                int(
                    trial.suggest_categorical(
                        f"neurons_{index}",
                        choices,
                    )
                )
                for index in range(count)
            )

        layer_limit: int = min(
            self.search_space.max_num_layers,
            len(choices),
        )
        count = trial.suggest_int("n_layers", 1, layer_limit)

        features: list[int] = []
        previous_index: int = -1

        for layer_index in range(count):
            # Reserve sufficient larger feature counts for later layers.
            maximum_index: int = len(choices) - (count - layer_index)

            feature_index: int = trial.suggest_int(
                f"feature_index_{layer_index}",
                previous_index + 1,
                maximum_index,
            )

            features.append(choices[feature_index])
            previous_index = feature_index

        return tuple(features)
