from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path

import numpy as np
import optuna
from optuna.storages import JournalStorage

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_DATA
from src.modules.data_management.hashing import (
    canonical_hash,
)
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.optimization.experiment_config import (
    ExperimentConfigBuilder,
)
from src.modules.neuronal_networks.optimization.journal_storage import (
    create_journal_storage,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    ChannelOptimizationResult,
    NetworkArchitecture,
    NetworkSearchSpace,
    NetworkType,
    checked_network_type,
)
from src.modules.neuronal_networks.optimization.study_resume import (
    find_matching_study,
    validate_resume_config,
)
from src.modules.neuronal_networks.optimization.trial_budget import (
    remaining_trial_counts,
)
from src.modules.neuronal_networks.optimization.validation import (
    validate_search_settings,
)
from src.modules.neuronal_networks.optimization.worker_runner import (
    OptimizationWorkerRunner,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import EventType, PipelineEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OptimizationResult:
    hidden_layers: tuple[int, ...]
    mse: float | None
    r_squared: float | None
    trial_number: int


class NNOptimizer:
    def __init__(
        self,
        data: TrainValidationTestDataTensors,
        progress_queue: ProcessQueue[PipelineEvent],
        trainer: NNTrainer,
        network_type: NetworkType,
        channel_index: int,
        search_space: NetworkSearchSpace,
        num_workers: int = 4,
        n_trials: int = 50,
        seed: int = 42,
        worker_timeout_seconds: float | None = None,
        log_queue: ProcessQueue[logging.LogRecord] | None = None,
        cancellation: CancellationToken | None = None,
        trained_autoencoder: Conv3dAutoencoder | None = None,
        resume_study_name: str | None = None,
        point_batch_size: int | None = None,
    ) -> None:
        validate_search_settings(
            search_space.max_num_layers,
            search_space.max_num_units_per_layer,
            search_space.unit_step,
            n_trials,
            num_workers,
        )

        if network_type not in ("MLP", "CNN"):
            raise ValueError("network_type must be 'MLP' or 'CNN'.")

        if type(channel_index) is not int or not 0 <= channel_index < len(
            OUTPUT_NEURON_LIST
        ):
            raise ValueError("Invalid output channel index.")

        if network_type == "CNN" and trained_autoencoder is not None:
            raise ValueError("CNN optimization cannot receive a trained autoencoder.")

        if type(seed) is not int or not 0 <= seed <= 2**32 - num_workers:
            raise ValueError("Invalid seed.")

        if worker_timeout_seconds is not None and (
            not np.isfinite(worker_timeout_seconds) or worker_timeout_seconds <= 0
        ):
            raise ValueError("Worker timeout must be finite and positive.")

        self.data: TrainValidationTestDataTensors = data
        self.progress_queue: ProcessQueue[PipelineEvent] = progress_queue
        self.log_queue: ProcessQueue[logging.LogRecord] | None = log_queue
        self.trainer: NNTrainer = trainer

        self.network_type: NetworkType = network_type
        self.channel_index: int = channel_index
        self.search_space: NetworkSearchSpace = search_space

        self.trained_autoencoder: Conv3dAutoencoder | None = copy.deepcopy(
            trained_autoencoder
        )

        if self.trained_autoencoder is not None:
            if self.trained_autoencoder.input_channels != 1:
                raise ValueError("The supplied CNN must process one output channel.")

            expected_shape: tuple[int, ...] = tuple(data.train.map_tensor.shape[1:-1])

            if tuple(self.trained_autoencoder.map_shape) != expected_shape:
                raise ValueError("The supplied CNN has an incompatible map shape.")

            self.trained_autoencoder.eval()
            self.trained_autoencoder.requires_grad_(False)

        self.cancellation: CancellationToken = (
            cancellation if cancellation is not None else CancellationToken()
        )

        self.num_workers: int = num_workers
        self.n_trials: int = n_trials
        self.seed: int = seed
        self.worker_timeout_seconds: float | None = worker_timeout_seconds

        self.channel_result: ChannelOptimizationResult | None = None

        if resume_study_name is not None and (
            not isinstance(resume_study_name, str)
            or len(resume_study_name) != 64
            or any(
                character not in "0123456789abcdef" for character in resume_study_name
            )
        ):
            raise ValueError("resume_study_name must be a 64-character lowercase hash.")

        self.point_batch_size: int | None = point_batch_size

        self.experiment_config: dict[str, object] = ExperimentConfigBuilder(
            data=self.data,
            trainer=self.trainer,
            network_type=self.network_type,
            channel_index=self.channel_index,
            search_space=self.search_space,
            num_workers=self.num_workers,
            seed=self.seed,
            trained_autoencoder=self.trained_autoencoder,
            point_batch_size=self.point_batch_size,
        ).build()
        self.current_fingerprint = canonical_hash(self.experiment_config)

        if resume_study_name is None:
            resume_study_name = find_matching_study(
                optimization_directory=PATH_DATA / "optimization",
                current_config=self.experiment_config,
            )

        self.resume_study_name = resume_study_name

        self.fingerprint = (
            self.current_fingerprint if resume_study_name is None else resume_study_name
        )
        self.study_name = self.fingerprint

        self.experiment_dir = PATH_DATA / "optimization" / self.study_name
        self.journal_path: Path = (self.experiment_dir / "study.journal").resolve()

        if resume_study_name is not None and not self.journal_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume study; journal does not exist: {self.journal_path}"
            )

        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.storage: JournalStorage = create_journal_storage(self.journal_path)

    def run(self) -> None:
        self.cancellation.raise_if_requested()
        study = self._prepare_study()

        completed_count = len(
            study.get_trials(
                deepcopy=False,
                states=(optuna.trial.TrialState.COMPLETE,),
            )
        )

        target_trials = self.n_trials * self.num_workers

        worker_trial_counts = remaining_trial_counts(
            target_trials=target_trials,
            completed_trials=completed_count,
            num_workers=self.num_workers,
        )

        logger.info(
            "Trial budget: channel=%s target=%d completed=%d remaining=%d quotas=%s",
            OUTPUT_NEURON_LIST[self.channel_index],
            target_trials,
            completed_count,
            sum(worker_trial_counts),
            worker_trial_counts,
        )

        credited_trials = min(completed_count, target_trials)

        if credited_trials:
            self.progress_queue.put(
                PipelineEvent(
                    event_type=EventType.PROGRESS,
                    increment=credited_trials,
                    outcome="trials_restored",
                )
            )

        self.cancellation.raise_if_requested()
        OptimizationWorkerRunner(
            data=self.data,
            trainer=self.trainer,
            network_type=checked_network_type(self.network_type),
            channel_index=self.channel_index,
            search_space=self.search_space,
            progress_queue=self.progress_queue,
            study_name=self.study_name,
            journal_path=self.journal_path,
            seed=self.seed,
            cancellation=self.cancellation,
            worker_timeout_seconds=self.worker_timeout_seconds,
            log_queue=self.log_queue,
            trained_autoencoder=self.trained_autoencoder,
            point_batch_size=self.point_batch_size,
        ).run(worker_trial_counts)

        self.cancellation.raise_if_requested()

        study: optuna.Study = optuna.load_study(
            study_name=self.study_name,
            storage=self.storage,
        )

        completed_trials = study.get_trials(
            deepcopy=False,
            states=(optuna.trial.TrialState.COMPLETE,),
        )

        if not completed_trials:
            raise RuntimeError(
                "Optimization finished without a completed trial "
                f"for channel {OUTPUT_NEURON_LIST[self.channel_index]}."
            )

        best_trial: optuna.trial.FrozenTrial = study.best_trial
        objective_value: float | None = best_trial.value

        if objective_value is None:
            raise ValueError("The best trial has no objective value.")

        best_loss: float = float(objective_value)

        if not np.isfinite(best_loss):
            raise ValueError("The best trial has a non-finite objective value.")

        raw_architecture: object = best_trial.user_attrs.get("architecture")

        if not isinstance(raw_architecture, dict):
            raise TypeError("The best trial has no valid architecture information.")

        if raw_architecture.get("network_type") != self.network_type:
            raise ValueError("The best trial belongs to a different network type.")

        if best_trial.user_attrs.get("channel_index") != self.channel_index:
            raise ValueError("The best trial belongs to a different output channel.")

        raw_layers: object = raw_architecture.get("layers")

        if (
            not isinstance(raw_layers, list)
            or not raw_layers
            or any(type(value) is not int for value in raw_layers)
        ):
            raise ValueError("Invalid layer sizes in the best trial.")

        raw_latent_dim: object = raw_architecture.get("latent_dim")

        if raw_latent_dim is not None and type(raw_latent_dim) is not int:
            raise ValueError("Invalid latent dimension in the best trial.")

        raw_input_channels: object = raw_architecture.get("input_channels")

        if type(raw_input_channels) is not int:
            raise ValueError("Invalid input channel count in the best trial.")

        architecture: NetworkArchitecture = NetworkArchitecture(
            network_type=checked_network_type(self.network_type),
            layers=tuple(raw_layers),
            latent_dim=raw_latent_dim,
            input_channels=raw_input_channels,
        )

        self.channel_result = ChannelOptimizationResult(
            channel_index=self.channel_index,
            architecture=architecture,
            validation_loss=best_loss,
            r_squared=None,
            trial_number=best_trial.number,
        )

        logger.info(
            "Optimization completed: channel=%s, type=%s, "
            "layers=%s, latent_dim=%s, validation_loss=%g, loss_function=%s, scope=%s",
            OUTPUT_NEURON_LIST[self.channel_index],
            self.network_type,
            architecture.layers,
            architecture.latent_dim,
            best_loss,
            self.trainer.loss_function,
            best_trial.user_attrs.get("loss_scope"),
        )

    def _prepare_study(self) -> optuna.Study:
        if self.resume_study_name is not None:
            study = optuna.load_study(
                study_name=self.study_name,
                storage=self.storage,
            )

            recorded_fingerprint = study.user_attrs.get("experiment_fingerprint")

            if recorded_fingerprint != self.study_name:
                raise ValueError("The requested study has an inconsistent identity.")

            validate_resume_config(
                saved_config=study.user_attrs.get("experiment_config"),
                saved_fingerprint=recorded_fingerprint,
                current_config=self.experiment_config,
            )

            study.set_user_attr(
                "last_resume_fingerprint",
                self.current_fingerprint,
            )
            study.set_user_attr(
                "last_resume_config",
                self.experiment_config,
            )

            logger.info(
                "Validated existing study for resume: channel=%s study=%s journal=%s",
                OUTPUT_NEURON_LIST[self.channel_index],
                self.study_name,
                self.journal_path,
            )

            return study

        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction="minimize",
            load_if_exists=True,
        )

        existing_fingerprint = study.user_attrs.get("experiment_fingerprint")

        if existing_fingerprint is None and study.get_trials(deepcopy=False):
            raise ValueError(
                "The study in question contains trials without an experiment ID."
            )

        if (
            existing_fingerprint is not None
            and existing_fingerprint != self.fingerprint
        ):
            raise ValueError("The study forms part of a different experiment.")

        study.set_user_attr(
            "experiment_fingerprint",
            self.fingerprint,
        )
        study.set_user_attr(
            "experiment_config",
            self.experiment_config,
        )

        return study
