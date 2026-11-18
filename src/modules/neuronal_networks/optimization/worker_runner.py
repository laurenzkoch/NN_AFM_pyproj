"""Start, supervise and clean up the Optuna worker processes."""

import logging
import sys
import time
from dataclasses import dataclass
from multiprocessing import Process
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path

from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.neuronal_networks.optimization.search_worker import (
    optuna_worker,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import PipelineEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OptimizationWorkerRunner:
    data: TrainValidationTestDataTensors
    trainer: NNTrainer
    network_type: NetworkType
    channel_index: int
    search_space: NetworkSearchSpace
    progress_queue: ProcessQueue[PipelineEvent]
    study_name: str
    journal_path: Path
    seed: int
    cancellation: CancellationToken
    worker_timeout_seconds: float | None = None
    log_queue: ProcessQueue[logging.LogRecord] | None = None
    trained_autoencoder: Conv3dAutoencoder | None = None
    point_batch_size: int | None = None

    def run(
        self,
        worker_trial_counts: tuple[int, ...],
    ) -> None:
        processes: list[Process] = []
        deadline = (
            None
            if self.worker_timeout_seconds is None
            else time.monotonic() + self.worker_timeout_seconds
        )

        worker_data: TrainValidationTestDataTensors = TrainValidationTestDataTensors(
            train=self.data.train.select_channel(self.channel_index),
            validation=self.data.validation.select_channel(self.channel_index),
            test=None,
            map_axes=self.data.map_axes,
            target_minimum=self.data.target_minimum,
            target_denominator=self.data.target_denominator,
            split_machine_ids={
                **self.data.split_machine_ids,
                "test": (),
            },
            source_hashes=self.data.source_hashes,
        )

        try:
            for index, trial_count in enumerate(worker_trial_counts):
                self.cancellation.raise_if_requested()

                if trial_count == 0:
                    continue

                process = Process(
                    target=optuna_worker,
                    kwargs={
                        "data": worker_data,
                        "trainer": self.trainer,
                        "network_type": self.network_type,
                        "channel_index": self.channel_index,
                        "data_channel_index": 0,
                        "search_space": self.search_space,
                        "n_trials": trial_count,
                        "progress_queue": self.progress_queue,
                        "study_name": self.study_name,
                        "journal_path": self.journal_path,
                        "seed": self.seed + index,
                        "objective_seed": self.seed,
                        "log_queue": self.log_queue,
                        "trained_autoencoder": self.trained_autoencoder,
                        "point_batch_size": self.point_batch_size,
                    },
                )

                processes.append(process)
                process.start()

            while True:
                self.cancellation.raise_if_requested()

                for process in processes:
                    self.cancellation.raise_if_requested()
                    process.join(timeout=0.1)
                    if process.exitcode not in (None, 0):
                        raise RuntimeError(
                            f"Worker {process.pid} failed: {process.exitcode}"
                        )
                if all(p.exitcode is not None for p in processes):
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Optimization worker budget exceeded")

        finally:
            original_error = sys.exc_info()[1]
            try:
                self._cleanup_workers(processes)
            except Exception as cleanup_error:
                if original_error is None:
                    raise
                original_error.add_note(f"Cleanup error: {cleanup_error!r}")
                logger.exception("Worker cleanup also fail")

    @staticmethod
    def _cleanup_workers(processes: list[Process]) -> None:
        started_processes = [
            process for process in processes if process.pid is not None
        ]
        errors = []
        for process in started_processes:
            try:
                if process.is_alive():
                    process.terminate()
            except Exception as exc:  # noqa: BLE001 # Collect errors so cleanup continues for the other processes.
                errors.append(exc)

        for process in started_processes:
            try:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                if process.is_alive():
                    raise RuntimeError(f"Worker {process.pid} still alive")
                process.close()
            except Exception as exc:  # noqa: BLE001 # Collect errors so cleanup continues for the other processes.
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Worker cleanup failed", errors)
