import copy
import logging
import math
import time

import torch

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.training_settings import LossFunction
from src.modules.neuronal_networks.data.pointwise import (
    DEFAULT_POINT_BATCH_SIZE,
    POINT_FEATURE_NAMES,
    MapAxes,
    iter_point_batches,
    operating_point_grid,
)
from src.modules.neuronal_networks.data.tensors import MachineDataTensor
from src.modules.neuronal_networks.models.autoencoder import Conv3dAutoencoder
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.training.losses import (
    RELATIVE_ERROR_MIN_DENOMINATOR,
    TargetScale,
    relative_squared_loss,
)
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
        weight_decay: float = 1e-3,
        num_epochs: int = 2000,
        patience: int = 50,
        *,
        loss_function: LossFunction = "mse",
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

        if loss_function not in ("mse", "relative_squared"):
            raise ValueError("Unknown training loss function.")

        self.loss_function: LossFunction = loss_function
        self._target_scale: TargetScale | None = None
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
        point_map_axes: MapAxes | None = None,
        point_batch_size: int = DEFAULT_POINT_BATCH_SIZE,
        target_scale: TargetScale | None = None,
    ) -> MLP | Conv3dAutoencoder:

        if cancellation is not None:
            cancellation.raise_if_requested()

        if self.loss_function == "relative_squared" and target_scale is None:
            raise ValueError("Relative loss requires physical target scaling.")

        self._target_scale = target_scale

        if (
            isinstance(neuronal_network, Conv3dAutoencoder)
            and trained_autoencoder is not None
        ):
            raise ValueError(
                "trained_autoencoder cannot be used with Conv3dAutoencoder"
            )

        point_grid: torch.Tensor | None = None

        if point_map_axes is not None:
            if not isinstance(neuronal_network, MLP) or trained_autoencoder is not None:
                raise ValueError(
                    "Pointwise training requires an MLP without an autoencoder."
                )

            if neuronal_network.num_input_neurons != len(
                POINT_FEATURE_NAMES
            ) or neuronal_network.output_dims != (1,):
                raise ValueError(
                    "Pointwise training requires the configured point features "
                    "and one scalar output per MLP."
                )

            if type(point_batch_size) is not int or point_batch_size < 1:
                raise ValueError("Point batch size must be a positive integer.")

            geometry: torch.Tensor = train_data.geometry_tensor
            point_grid = operating_point_grid(
                point_map_axes,
                dtype=geometry.dtype,
                device=geometry.device,
            )
            expected_map_shape: tuple[int, ...] = (
                *(len(point_map_axes[name]) for name in AXIS_LIST),
                1,
            )

            for split_name, split in (
                ("train", train_data),
                ("validation", validation_data),
            ):
                if (
                    split.map_tensor.ndim != 5
                    or tuple(split.map_tensor.shape[1:]) != expected_map_shape
                ):
                    raise ValueError(
                        f"Pointwise {split_name} maps must match the grid "
                        "and contain exactly one output channel."
                    )

            logger.info(
                "Pointwise training configured: input_features=%d "
                "batch_size=%d train_points=%d validation_points=%d",
                len(POINT_FEATURE_NAMES),
                point_batch_size,
                train_data.map_tensor.numel(),
                validation_data.map_tensor.numel(),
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
            "loss_function": self.loss_function,
            "relative_min_denominator": (
                RELATIVE_ERROR_MIN_DENOMINATOR
                if self.loss_function == "relative_squared"
                else None
            ),
        }

        monitor = TrainingMonitor(
            details=details,
            started_at=started_at,
        )

        try:
            trained_network: MLP | Conv3dAutoencoder = self._training_process(
                cancellation=cancellation,
                monitor=monitor,
                point_grid=point_grid,
                point_batch_size=point_batch_size,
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
        point_grid: torch.Tensor | None = None,
        point_batch_size: int = DEFAULT_POINT_BATCH_SIZE,
    ) -> MLP | Conv3dAutoencoder:
        for epoch in range(self.num_epochs):
            if cancellation is not None:
                cancellation.raise_if_requested()

            if point_grid is None:
                training_loss = self._train()

                if cancellation is not None:
                    cancellation.raise_if_requested()

                validation_loss = self._validation()
            else:
                training_loss = self._run_point_epoch(
                    self.train_data,
                    point_grid,
                    batch_size=point_batch_size,
                    training=True,
                    cancellation=cancellation,
                )
                validation_loss = self._run_point_epoch(
                    self.validation_data,
                    point_grid,
                    batch_size=point_batch_size,
                    training=False,
                    cancellation=cancellation,
                )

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

    def _run_point_epoch(
        self,
        data: MachineDataTensor,
        point_grid: torch.Tensor,
        *,
        batch_size: int,
        training: bool,
        cancellation: CancellationToken | None,
    ) -> float:
        network = self.neuronal_network
        optimizer = self.optimizer

        if not isinstance(network, MLP) or optimizer is None:
            raise RuntimeError("Pointwise training requires an initialized MLP.")

        network.train(training)
        squared_error_sum: float = 0.0
        point_count: int = 0

        with torch.set_grad_enabled(training):
            for batch in iter_point_batches(
                data,
                point_grid,
                channel_index=0,
                batch_size=batch_size,
            ):
                if cancellation is not None:
                    cancellation.raise_if_requested()

                if training:
                    optimizer.zero_grad()

                prediction: torch.Tensor = network(batch.inputs)
                loss: torch.Tensor = self._checked_loss(batch.targets, prediction)
                loss_value: float = self._finite_loss_value(
                    loss,
                    training=training,
                )

                if training:
                    self._backward_and_step(loss, optimizer)

                batch_points: int = batch.targets.numel()
                squared_error_sum += loss_value * batch_points
                point_count += batch_points

                del prediction, loss, batch

        if point_count == 0:
            raise ValueError("No points were processed during the epoch.")

        return squared_error_sum / point_count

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
                loss = self._checked_loss(small_map, small_map_pred)
            else:
                map_prediction = mlp_prediction
                loss = self._checked_loss(data.map_tensor, map_prediction)

        elif (
            isinstance(self.neuronal_network, Conv3dAutoencoder)
            and self.trained_autoencoder is None
        ):
            map_prediction = self.neuronal_network(data.map_tensor)
            loss = self._checked_loss(data.map_tensor, map_prediction)
        else:
            raise RuntimeError("Unknown neuronal network type")

        loss_value: float = self._finite_loss_value(
            loss,
            training=true_for_training,
        )

        if true_for_training:
            self._backward_and_step(loss, optimizer)

        return loss_value

    @staticmethod
    def _finite_loss_value(
        loss: torch.Tensor,
        *,
        training: bool,
    ) -> float:
        value: float = float(loss.detach().item())

        if not math.isfinite(value):
            phase: str = "training" if training else "validation"
            raise FloatingPointError(
                f"Non-finite {phase} loss: {value}. "
                "Check input data, normalization and model outputs."
            )

        return value

    def _backward_and_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> None:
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

    def _checked_loss(
        self,
        target: torch.Tensor,
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        if target.shape != prediction.shape:
            raise ValueError(
                "Prediction and target shapes must match: "
                f"prediction={tuple(prediction.shape)}, "
                f"target={tuple(target.shape)}."
            )

        if target.numel() == 0:
            raise ValueError("Cannot calculate loss for empty tensors.")

        if self.loss_function == "mse":
            return self.criterion(prediction, target)

        scale = self._target_scale

        if scale is None:
            raise RuntimeError("Relative loss has no target scaling.")

        return relative_squared_loss(target, prediction, scale=scale)

    def _early_stopping(self, validation_loss: float) -> bool:
        if validation_loss < self.best_validation_loss - 1e-6:
            self.best_validation_loss = validation_loss
            self.best_model_state = copy.deepcopy(self.neuronal_network.state_dict())
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        return self.epochs_without_improvement >= self.patience
