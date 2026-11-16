"""Train fresh networks while retaining a combined model's fixed CNNs."""

import logging
from dataclasses import dataclass, field
from multiprocessing.queues import Queue as ProcessQueue

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.architecture import (
    RawModelArchitecture,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.raw_networks import (
    RawNetworks,
    create_raw_networks,
)
from src.modules.neuronal_networks.models.surrogate import (
    SurrogateModel,
)
from src.modules.neuronal_networks.training.autoencoder_collection import (
    AutoencoderCollectionTrainer,
)
from src.modules.neuronal_networks.training.surrogate import (
    SurrogateModelTrainer,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import EventType, PipelineEvent

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RawTrainingService:
    architecture: RawModelArchitecture
    data: TrainValidationTestDataTensors
    trainer: NNTrainer
    seed: int
    progress_queue: ProcessQueue[PipelineEvent]
    cancellation: CancellationToken

    fixed_autoencoders: AutoencoderCollection | None = None

    result: SurrogateModel | AutoencoderCollection | None = field(
        default=None,
        init=False,
    )

    def _on_channel_complete(
        self,
        channel_index: int,
    ) -> None:
        self.progress_queue.put(
            PipelineEvent(
                event_type=EventType.PROGRESS,
                text=(
                    f"Training {channel_index + 1}/"
                    f"{len(OUTPUT_NEURON_LIST)}: "
                    f"{OUTPUT_NEURON_LIST[channel_index]} "
                    "abgeschlossen"
                ),
                increment=1,
                outcome="training_channel_completed",
            )
        )

        self.cancellation.raise_if_requested()

    def run(self) -> None:
        self.cancellation.raise_if_requested()

        networks: RawNetworks = create_raw_networks(
            self.architecture,
            seed=self.seed,
            fixed_autoencoders=self.fixed_autoencoders,
        )

        logger.info(
            "Raw-model training started: "
            "kind=%s channels=%d "
            "fixed_autoencoders=%s seed=%d",
            self.architecture.model_kind,
            len(self.architecture.channels),
            self.fixed_autoencoders is not None,
            self.seed,
        )

        trained: SurrogateModel | AutoencoderCollection

        if self.architecture.model_kind == "autoencoders":
            trained = AutoencoderCollectionTrainer(self.trainer).fit(
                autoencoders=networks.autoencoders,
                data=self.data,
                copy_models=False,
                cancellation=self.cancellation,
                on_channel_complete=(self._on_channel_complete),
            )

        else:
            if networks.surrogate is None:
                raise RuntimeError("The raw architecture contains no MLPs.")

            trained = SurrogateModelTrainer(self.trainer).fit(
                model=networks.surrogate,
                data=self.data,
                autoencoders=networks.fixed_autoencoders,
                copy_autoencoders=False,
                cancellation=self.cancellation,
                on_channel_complete=(self._on_channel_complete),
            )

        self.cancellation.raise_if_requested()
        self.result = trained

        logger.info(
            "Raw-model training completed: kind=%s",
            self.architecture.model_kind,
        )
