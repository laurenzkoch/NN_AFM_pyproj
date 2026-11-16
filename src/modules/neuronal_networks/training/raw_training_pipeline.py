"""Connect standalone raw-model training to the existing pipeline GUI."""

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
from src.modules.neuronal_networks.models.surrogate import (
    SurrogateModel,
)
from src.modules.neuronal_networks.training.raw_training_service import (
    RawTrainingService,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.contracts import PipelineUIFactory
from src.modules.runtime.events import EventType, PipelineEvent
from src.modules.runtime.pipeline import MyPipeline


class RawTrainingPipeline(MyPipeline):
    def __init__(
        self,
        *,
        architecture: RawModelArchitecture,
        data: TrainValidationTestDataTensors,
        trainer: NNTrainer,
        seed: int,
        fixed_autoencoders: AutoencoderCollection | None = None,
        ui_factory: PipelineUIFactory | None = None,
    ) -> None:
        if tuple(data.train.map_tensor.shape[1:-1]) != architecture.map_shape:
            raise ValueError("Training data dimensions differ from the raw model.")

        if (architecture.fixed_autoencoders is not None) != (
            fixed_autoencoders is not None
        ):
            raise ValueError(
                "The combined raw model requires its trained CNN collection."
            )

        prepared = (
            fixed_autoencoders.prepare_data(
                data,
                copy_data=False,
            )
            if fixed_autoencoders is not None
            else data
        )

        super().__init__(
            service_name="Raw model training",
            num_kernel=1,
            ui_factory=ui_factory,
        )

        self.data: TrainValidationTestDataTensors = prepared

        self.max_progress_steps = len(OUTPUT_NEURON_LIST)
        self.completed_channels: int = 0
        self.status_text: str = "Ready"

        self.service: RawTrainingService = RawTrainingService(
            architecture=architecture,
            data=prepared,
            trainer=trainer,
            seed=seed,
            progress_queue=self.progress_queue,
            cancellation=self.cancellation,
            fixed_autoencoders=fixed_autoencoders,
        )

    def start(
        self,
    ) -> SurrogateModel | AutoencoderCollection:
        self._claim_run()
        self._run_pipeline()

        result = self.service.result

        if result is None:
            raise RuntimeError("Training completed without a model result.")

        return result

    def _queue_adapter(
        self,
        event: PipelineEvent,
    ) -> tuple[int, str, bool]:
        terminal = event.event_type in (
            EventType.FINISHED,
            EventType.FAILED,
            EventType.CANCELLED,
        )

        if event.text:
            self.status_text = event.text

        if (
            event.event_type == EventType.PROGRESS
            and event.outcome == "training_channel_completed"
        ):
            self.completed_channels += event.increment

        return (
            self.completed_channels,
            self.status_text,
            terminal,
        )
