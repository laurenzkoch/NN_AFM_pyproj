import logging

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_TRAINING_DATA
from src.config.training_settings import LossFunction
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.data.tensors import TrainValidationTestDataTensors
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.surrogate import SurrogateModel
from src.modules.neuronal_networks.optimization.optimization_service import (
    OptimizationService,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    ChannelOptimizationResult,
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.neuronal_networks.optimization.validation import (
    validate_search_settings,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.contracts import PipelineUIFactory
from src.modules.runtime.events import EventType, PipelineEvent
from src.modules.runtime.pipeline import MyPipeline

logger = logging.getLogger(__name__)


class OptimizationPipline(MyPipeline):
    def __init__(
        self,
        training_filenames: tuple[str, ...],
        network_type: NetworkType,
        search_space: NetworkSearchSpace,
        n_trials: int,
        num_kernel: int,
        learning_rate: float = 1e-3,
        patience: int = 50,
        num_epochs: int = 2000,
        weight_decay: float = 1e-3,
        test_filenames: tuple[str, ...] = (),
        seed: int = 42,
        worker_timeout_seconds: float | None = None,
        autoencoders: AutoencoderCollection | None = None,
        ui_factory: PipelineUIFactory | None = None,
        resume_studies: dict[str, str] | None = None,
        point_batch_size: int | None = None,
        loss_function: LossFunction = "mse",
    ) -> None:
        validate_search_settings(
            search_space.max_num_layers,
            search_space.max_num_units_per_layer,
            search_space.unit_step,
            n_trials,
            1,
        )

        if network_type not in ("MLP", "CNN"):
            raise ValueError("network_type must be 'MLP' or 'CNN'.")

        if network_type == "CNN" and autoencoders is not None:
            raise ValueError("CNN optimization cannot receive trained autoencoders.")
        if point_batch_size is not None:
            if type(point_batch_size) is not int or point_batch_size < 1:
                raise ValueError("Point batch size must be a positive integer.")

            if network_type != "MLP" or autoencoders is not None:
                raise ValueError(
                    "Pointwise optimization requires MLP without autoencoders."
                )

        trainer: NNTrainer = NNTrainer(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            num_epochs=num_epochs,
            patience=patience,
            loss_function=loss_function,
        )

        super().__init__(
            service_name="Optimization",
            num_kernel=num_kernel,
            ui_factory=ui_factory,
        )

        try:
            excluded_test_machine_ids: set[str] = set()

            if autoencoders is not None:
                for split_name in ("train", "validation"):
                    excluded_test_machine_ids.update(
                        autoencoders.split_machine_ids.get(split_name, ())
                    )

            self.data: TrainValidationTestDataTensors = DataLoader(
                PATH_TRAINING_DATA
            ).load_many(
                training_filenames=training_filenames,
                test_filenames=tuple(test_filenames),
                excluded_test_machine_ids=excluded_test_machine_ids,
            )

            if autoencoders is not None:
                self.data = autoencoders.prepare_data(
                    self.data,
                    copy_data=False,
                )

            self.network_type: NetworkType = network_type
            self.trainer: NNTrainer = trainer
            self.completed_trials: int = 0
            self.status_text: str = "Ready"

            self.max_progress_steps: int = (
                len(OUTPUT_NEURON_LIST) * n_trials * self.num_workers
            )

            self.service: OptimizationService = OptimizationService(
                data=self.data,
                trainer=self.trainer,
                network_type=network_type,
                search_space=search_space,
                progress_queue=self.progress_queue,
                log_queue=self.log_queue,
                cancellation=self.cancellation,
                num_workers=self.num_workers,
                n_trials=n_trials,
                seed=seed,
                worker_timeout_seconds=worker_timeout_seconds,
                autoencoders=autoencoders,
                resume_studies=dict(resume_studies or {}),
                point_batch_size=point_batch_size,
            )

        except BaseException:
            try:
                self._close_queues()
            except (
                OSError,
                ValueError,
                RuntimeError,
            ):
                logger.exception(
                    "Queue cleanup failed during optimization initialization"
                )
            raise

        self.optimization_results: tuple[ChannelOptimizationResult, ...] = ()

        self.result: SurrogateModel | AutoencoderCollection | None = None

    def run(self) -> SurrogateModel | AutoencoderCollection:
        return self.start()

    def start(self) -> SurrogateModel | AutoencoderCollection:
        self._claim_run()
        self._run_pipeline()

        result: SurrogateModel | AutoencoderCollection | None = self.service.result

        if result is None:
            raise RuntimeError("Optimization finished without trained networks.")

        self.optimization_results = self.service.optimization_results
        self.result = result

        return result

    def _queue_adapter(
        self,
        event: PipelineEvent,
    ) -> tuple[int, str, bool]:
        finished: bool = False

        if event.event_type == EventType.STARTED:
            self.status_text = event.text

        elif event.event_type == EventType.PROGRESS:
            if event.outcome in ("trial_completed", "trials_restored"):
                self.completed_trials += event.increment

        elif event.event_type in (
            EventType.FINISHED,
            EventType.CANCELLED,
            EventType.FAILED,
        ):
            self.status_text = event.text
            finished = True

        return self.completed_trials, self.status_text, finished
