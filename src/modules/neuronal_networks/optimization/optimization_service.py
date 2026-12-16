import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.queues import Queue as ProcessQueue

import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.neuronal_networks.data.pointwise import (
    DEFAULT_POINT_BATCH_SIZE,
    POINT_FEATURE_NAMES,
)
from src.modules.neuronal_networks.data.tensors import (
    TrainTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.raw_networks import RawNetworks
from src.modules.neuronal_networks.models.surrogate import (
    SubSurrogateModel,
    SurrogateModel,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    ChannelOptimizationResult,
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.neuronal_networks.optimization.optimizer import NNOptimizer
from src.modules.neuronal_networks.training.final_training_session import (
    run_final_training_session,
)
from src.modules.neuronal_networks.training.monitoring import TrainingOutcome
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import EventType, PipelineEvent

type FinalTrainingCallback = Callable[
    [
        TrainTestDataTensors,
        SurrogateModel | AutoencoderCollection,
        tuple[TrainingOutcome, ...],
        tuple[ChannelOptimizationResult, ...],
    ],
    None,
]

logger = logging.getLogger(__name__)


@dataclass
class OptimizationService:
    data: TrainTestDataTensors
    trainer: NNTrainer
    network_type: NetworkType
    search_space: NetworkSearchSpace
    progress_queue: ProcessQueue[PipelineEvent]
    log_queue: ProcessQueue[logging.LogRecord] | None
    cancellation: CancellationToken
    num_workers: int
    n_trials: int
    seed: int
    worker_timeout_seconds: float | None = None
    autoencoders: AutoencoderCollection | None = None
    resume_studies: dict[str, str] = field(default_factory=dict)
    point_batch_size: int | None = None

    on_final_training_run: FinalTrainingCallback | None = None

    optimization_results: tuple[ChannelOptimizationResult, ...] = field(
        default=(),
        init=False,
    )
    result: SurrogateModel | AutoencoderCollection | None = field(
        default=None,
        init=False,
    )

    def run(self) -> None:
        if self.network_type not in ("MLP", "CNN"):
            raise ValueError("network_type must be 'MLP' or 'CNN'.")

        if self.network_type == "CNN" and self.autoencoders is not None:
            raise ValueError("CNN optimization cannot receive trained autoencoders.")

        if self.autoencoders is not None:
            self.autoencoders.validate_compatible(self.data)

        results: list[ChannelOptimizationResult] = []

        for channel_index, channel_name in enumerate(OUTPUT_NEURON_LIST):
            self.cancellation.raise_if_requested()

            self.progress_queue.put(
                PipelineEvent(
                    event_type=EventType.STARTED,
                    text=(
                        f"Optimierung {channel_index + 1}/"
                        f"{len(OUTPUT_NEURON_LIST)}: {channel_name}"
                    ),
                )
            )

            channel_autoencoder: Conv3dAutoencoder | None = None

            if self.autoencoders is not None:
                channel_autoencoder = self.autoencoders.for_channel(channel_name)

            optimizer: NNOptimizer = NNOptimizer(
                data=self.data,
                progress_queue=self.progress_queue,
                trainer=self.trainer,
                network_type=self.network_type,
                channel_index=channel_index,
                search_space=self.search_space,
                num_workers=self.num_workers,
                n_trials=self.n_trials,
                seed=self.seed,
                worker_timeout_seconds=self.worker_timeout_seconds,
                log_queue=self.log_queue,
                cancellation=self.cancellation,
                trained_autoencoder=channel_autoencoder,
                resume_study_name=self.resume_studies.get(channel_name),
                point_batch_size=self.point_batch_size,
            )
            optimizer.run()

            channel_result: ChannelOptimizationResult | None = optimizer.channel_result

            if channel_result is None:
                raise RuntimeError(
                    f"No optimization result for channel: {channel_name}"
                )

            results.append(channel_result)
            del optimizer

        self.optimization_results = tuple(results)
        self.cancellation.raise_if_requested()

        def save_run(
            data: TrainTestDataTensors,
            model: SurrogateModel | AutoencoderCollection,
            outcomes: tuple[TrainingOutcome, ...],
        ) -> None:
            if self.on_final_training_run is not None:
                self.on_final_training_run(
                    data, model, outcomes, self.optimization_results
                )

        self.result = run_final_training_session(
            data=self.data,
            make_networks=self._make_final_networks,
            make_trainer=lambda: NNTrainer(
                learning_rate=self.trainer.learning_rate,
                weight_decay=self.trainer.weight_decay,
                num_epochs=self.trainer.num_epochs,
                patience=self.trainer.patience,
                combi_loss_grid=self.trainer.combi_loss_grid,
            ),
            workers=self.num_workers,
            seed=self.seed,
            cancellation=self.cancellation,
            save_run=save_run,
            emit=self.progress_queue.put,
            keep_target_scaling=self.autoencoders is not None,
            point_batch_size=(
                DEFAULT_POINT_BATCH_SIZE
                if self.point_batch_size is None
                else self.point_batch_size
            ),
        )

    def _make_final_networks(self, data: TrainTestDataTensors) -> RawNetworks:
        map_shape: tuple[int, ...] = tuple(data.train.map_tensor.shape[1:-1])
        pointwise: bool = self.point_batch_size is not None
        input_count: int = (
            len(POINT_FEATURE_NAMES)
            if pointwise
            else data.train.geometry_tensor.shape[1]
        )

        mlp_parts: list[SubSurrogateModel] = []
        cnn_models: list[Conv3dAutoencoder] = []

        for channel_result in self.optimization_results:
            self.cancellation.raise_if_requested()

            architecture = channel_result.architecture
            channel_name: str = OUTPUT_NEURON_LIST[channel_result.channel_index]

            # Reproduce the initialization used by the selected trial.
            torch.manual_seed((self.seed + channel_result.trial_number) % 2**32)

            if architecture.network_type == "CNN":
                latent_dim: int | None = architecture.latent_dim

                if latent_dim is None:
                    raise ValueError(f"Missing latent dimension: {channel_name}")

                cnn_models.append(
                    Conv3dAutoencoder(
                        input_channels=architecture.input_channels,
                        features=architecture.layers,
                        latent_dim=latent_dim,
                        map_shape=map_shape,
                    )
                )
                continue

            output_dims: tuple[int, ...] = (*map_shape, 1)

            if pointwise:
                output_dims = (1,)
            elif self.autoencoders is not None:
                output_dims = (self.autoencoders.for_channel(channel_name).latent_dim,)

            mlp_parts.append(
                SubSurrogateModel(
                    mlp=MLP(
                        num_input_neurons=input_count,
                        hidden_layer_neurons=architecture.layers,
                        output_dims=output_dims,
                    )
                )
            )

        return RawNetworks(
            surrogate=(
                None
                if self.network_type == "CNN"
                else SurrogateModel(mlp_parts, pointwise=pointwise)
            ),
            autoencoders=tuple(cnn_models),
            fixed_autoencoders=self.autoencoders,
        )
