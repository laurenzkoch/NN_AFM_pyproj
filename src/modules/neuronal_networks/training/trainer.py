import copy
import logging
import math
import time

import torch

from src.modules.neuronal_networks.data.tensors import MachineDataTensor
from src.modules.neuronal_networks.models.autoencoder import Conv3dAutoencoder
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.training.monitoring import (
    TrainingDetails,
    TrainingMonitor,
)
from src.modules.runtime.cancellation import CancellationToken

logger = logging.getLogger(__name__)


class NNTrainer:
    def __init__(
        self,
        learning_rate: float = 1e-3,  # not smaller than 0.00001
        weight_decay: float = 1e-3,  #
        num_epochs: int = 2000,
        patience: int = 50,
    ) -> None:
        if type(patience) is not int or patience < 1:
            raise ValueError("patience must be a positive integer.")

        if type(num_epochs) is not int or num_epochs < 1:
            raise ValueError("num_epochs must be a positive integer.")

        if (
            isinstance(learning_rate, bool)
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive.")

        if (
            isinstance(weight_decay, bool)
            or not math.isfinite(weight_decay)
            or weight_decay < 0
        ):
            raise ValueError("weight_decay must be finite and non-negative.")

        # device
        self.torch_device = torch.device("cpu")

        # loss function
        self.criterion = torch.nn.MSELoss()

        # trainer settings
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.patience = patience

        # data
        self.train_data: MachineDataTensor
        self.validation_data: MachineDataTensor

        self.best_validation_loss = float("inf")
        self.best_model_state: dict[str, torch.Tensor] | None = None
        self.epochs_without_improvement: int
        self.optimizer: torch.optim.Optimizer | None = None

        self.neuronal_network: MLP | Conv3dAutoencoder
        self.trained_autoencoder: Conv3dAutoencoder | None

        self.training_duration_seconds: float | None = None
        self._small_map_shape: tuple[int, ...] | None = None
        self._small_map_indices: torch.Tensor | None = None

    def start(
        self,
        neuronal_network: MLP | Conv3dAutoencoder,
        train_data: MachineDataTensor,
        validation_data: MachineDataTensor,
        trained_autoencoder: Conv3dAutoencoder | None = None,
        *,
        cancellation: CancellationToken | None = None,
    ) -> MLP | Conv3dAutoencoder:

        if cancellation is not None:
            cancellation.raise_if_requested()

        if (
            isinstance(neuronal_network, Conv3dAutoencoder)
            and trained_autoencoder is not None
        ):
            raise ValueError(
                "trained_autoencoder cannot be used with Conv3dAutoencoder"
            )

        self.neuronal_network = neuronal_network
        self._move_to_device(self.neuronal_network)

        # trained_autoencoder
        self.trained_autoencoder = trained_autoencoder
        self._move_to_device(self.trained_autoencoder)
        self._freeze_autoencoder()

        # optimizer
        self.optimizer = torch.optim.Adam(
            self.neuronal_network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # data
        self.train_data = train_data
        self.train_data.shuffle()
        self.validation_data = validation_data

        self.best_validation_loss = float("inf")
        self.best_model_state = None
        self.epochs_without_improvement = 0

        self.training_duration_seconds = None
        self.neuronal_network.training_duration_seconds = None

        started_at: float = time.perf_counter()

        details: TrainingDetails = {
            "model_name": type(neuronal_network).__name__,
            "parameter_count": sum(
                parameter.numel() for parameter in neuronal_network.parameters()
            ),
            "parameter_bytes": sum(
                parameter.numel() * parameter.element_size()
                for parameter in neuronal_network.parameters()
            ),
            "train_shape": tuple(train_data.map_tensor.shape),
            "validation_shape": tuple(validation_data.map_tensor.shape),
            "max_epochs": self.num_epochs,
            "patience": self.patience,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "fixed_autoencoder": trained_autoencoder is not None,
        }

        monitor = TrainingMonitor(
            details=details,
            started_at=started_at,
        )

        try:
            trained_network: MLP | Conv3dAutoencoder = self._training_process(
                cancellation=cancellation,
                monitor=monitor,
            )

            if cancellation is not None:
                cancellation.raise_if_requested()

        except BaseException as error:
            monitor.interrupted(error)
            raise

        duration: float = time.perf_counter() - started_at

        self.training_duration_seconds = duration
        trained_network.training_duration_seconds = duration

        monitor.finished(self.best_validation_loss, duration)

        return trained_network

    def _training_process(
        self,
        *,
        cancellation: CancellationToken | None = None,
        monitor: TrainingMonitor | None = None,
    ) -> MLP | Conv3dAutoencoder:
        for epoch in range(self.num_epochs):
            if cancellation is not None:
                cancellation.raise_if_requested()

            training_loss: float = self._train()

            if cancellation is not None:
                cancellation.raise_if_requested()

            validation_loss: float = self._validation()

            if cancellation is not None:
                cancellation.raise_if_requested()

            stopped_early: bool = self._early_stopping(validation_loss)

            if monitor is not None:
                monitor.report_epoch(
                    epoch + 1,
                    training_loss,
                    validation_loss,
                    self.best_validation_loss,
                    stopped_early,
                )

            if stopped_early:
                break

        if cancellation is not None:
            cancellation.raise_if_requested()

        if self.best_model_state is not None:
            self.neuronal_network.load_state_dict(self.best_model_state)

        return self.neuronal_network

    def _move_to_device(
        self,
        an_object: torch.nn.Module | None,
    ) -> None:
        if an_object is not None:
            an_object.to(self.torch_device)

    def _freeze_autoencoder(self) -> None:
        if self.trained_autoencoder is not None:
            self.trained_autoencoder.eval()  # switch to evalutation mode
            for parameter in self.trained_autoencoder.parameters():
                parameter.requires_grad = False

    def _train(self) -> float:
        self.neuronal_network.train()
        return self._calc_loss(true_for_training=True)

    @torch.no_grad()
    def _validation(self) -> float:
        self.neuronal_network.eval()
        return self._calc_loss(true_for_training=False)

    def _calc_loss(self, true_for_training: bool) -> float:
        optimizer: torch.optim.Optimizer | None = self.optimizer

        if optimizer is None:
            raise RuntimeError(
                "The trainer has not been initialized. Call start() first."
            )

        if true_for_training:
            data = self.train_data
        else:
            data = self.validation_data

        if true_for_training:
            optimizer.zero_grad()

        if isinstance(self.neuronal_network, MLP):
            mlp_prediction = self.neuronal_network(data.geometry_tensor)
            if self.trained_autoencoder is not None:
                map_prediction = self.trained_autoencoder.decode(mlp_prediction)
                small_map_pred = self._get_small_map(map_prediction)
                small_map = self._get_small_map(data.map_tensor)
                loss = self._checked_mse(small_map, small_map_pred)
            else:
                map_prediction = mlp_prediction
                loss = self._checked_mse(data.map_tensor, map_prediction)

        elif (
            isinstance(self.neuronal_network, Conv3dAutoencoder)
            and self.trained_autoencoder is None
        ):
            map_prediction = self.neuronal_network(data.map_tensor)
            loss = self._checked_mse(data.map_tensor, map_prediction)
        else:
            raise RuntimeError("Unknown neuronal network type")

        if not bool(torch.isfinite(loss).item()):
            phase: str = "training" if true_for_training else "validation"
            raise FloatingPointError(
                f"Non-finite {phase} loss: {loss.item()}. "
                "Check input data, normalization and model outputs."
            )

        if true_for_training:
            loss.backward()

            for name, parameter in self.neuronal_network.named_parameters():
                gradient: torch.Tensor | None = parameter.grad

                if gradient is None:
                    continue

                if not bool(torch.isfinite(gradient).all().item()):
                    raise FloatingPointError(
                        f"Non-finite gradient in parameter '{name}'. "
                        "Optimizer step was skipped."
                    )

            optimizer.step()

        return float(loss.item())

    def _get_small_map(
        self,
        map_prediction: torch.Tensor,
    ) -> torch.Tensor:
        if map_prediction.ndim != 5:
            raise ValueError(f"Expected 5D tensor, got shape {map_prediction.shape}")

        map_shape: tuple[int, ...] = tuple(map_prediction.shape[1:-1])
        sparse_indices: torch.Tensor | None = self._small_map_indices

        if (
            sparse_indices is None
            or self._small_map_shape != map_shape
            or sparse_indices.device != map_prediction.device
        ):
            indices: list[list[int]] = [
                [0, (axis_size - 1) // 2, axis_size - 1] for axis_size in map_shape
            ]

            sparse_indices = torch.tensor(
                indices,
                dtype=torch.long,
                device=map_prediction.device,
            )

            self._small_map_shape = map_shape
            self._small_map_indices = sparse_indices

        return (
            map_prediction.index_select(1, sparse_indices[0])
            .index_select(2, sparse_indices[1])
            .index_select(3, sparse_indices[2])
        )

    def _checked_mse(
        self,
        target: torch.Tensor,
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        if target.shape != prediction.shape:
            raise ValueError(
                "Prediction and target shapes must match: "
                f"map_prediction_validation={tuple(prediction.shape)}, "
                f"target={tuple(target.shape)}."
            )

        if target.numel() == 0:
            raise ValueError("Cannot calculate loss for empty tensors.")

        return self.criterion(prediction, target)

    def _early_stopping(self, validation_loss: float) -> bool:
        if validation_loss < self.best_validation_loss - 1e-6:
            self.best_validation_loss = validation_loss
            self.best_model_state = copy.deepcopy(self.neuronal_network.state_dict())
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= self.patience:
            return True
        else:
            return False
