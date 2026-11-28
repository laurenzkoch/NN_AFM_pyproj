"""Train nested machine subsets concurrently and export them in order."""

import logging
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.neuronal_networks.data.pointwise import DEFAULT_POINT_BATCH_SIZE
from src.modules.neuronal_networks.data.tensors import TrainTestDataTensors
from src.modules.neuronal_networks.data.training_subsets import build_training_subset
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.raw_networks import RawNetworks
from src.modules.neuronal_networks.models.surrogate import SurrogateModel
from src.modules.neuronal_networks.training.autoencoder_collection import (
    AutoencoderCollectionTrainer,
)
from src.modules.neuronal_networks.training.monitoring import TrainingOutcome
from src.modules.neuronal_networks.training.surrogate import SurrogateModelTrainer
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import EventType, PipelineEvent

logger = logging.getLogger(__name__)

type TrainedModel = SurrogateModel | AutoencoderCollection
type SaveRun = Callable[
    [TrainTestDataTensors, TrainedModel, tuple[TrainingOutcome, ...]],
    None,
]

_INITIALIZATION_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class _CompletedRun:
    data: TrainTestDataTensors
    model: TrainedModel
    outcomes: tuple[TrainingOutcome, ...]


def run_final_training_session(
    *,
    data: TrainTestDataTensors,
    make_networks: Callable[[TrainTestDataTensors], RawNetworks],
    make_trainer: Callable[[], NNTrainer],
    workers: int,
    seed: int,
    cancellation: CancellationToken,
    save_run: SaveRun,
    emit: Callable[[PipelineEvent], None],
    keep_target_scaling: bool = False,
    point_batch_size: int = DEFAULT_POINT_BATCH_SIZE,
) -> TrainedModel:
    total = len(data.split_machine_ids["train"])
    if total < 1:
        raise ValueError("Final training requires at least one training machine.")
    if type(workers) is not int or workers < 1:
        raise ValueError("Final training workers must be a positive integer.")

    cancellation.raise_if_requested()
    worker_count = min(workers, total)
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    channel_count = len(OUTPUT_NEURON_LIST)

    logger.info(
        "Final training started: machines=%d channels=%d workers=%d",
        total,
        channel_count,
        worker_count,
    )
    emit(
        PipelineEvent(
            event_type=EventType.STARTED,
            text=f"Finales Training mit {worker_count} Workern",
            outcome="final_training_started",
            max_steps=total * channel_count,
        )
    )

    def train_size(count: int) -> _CompletedRun:
        cancellation.raise_if_requested()
        subset = build_training_subset(
            data, order[:count], keep_target_scaling=keep_target_scaling
        )
        trainer = make_trainer()
        outcomes: list[TrainingOutcome] = []

        def channel_completed(index: int) -> None:
            outcome = trainer.last_outcome
            if outcome is None or index != len(outcomes):
                raise RuntimeError("Missing or out-of-order channel outcome.")
            outcomes.append(outcome)
            emit(
                PipelineEvent(
                    event_type=EventType.PROGRESS,
                    text=f"{count}/{total} Maschinen · Kanal {index + 1}/{channel_count}",
                    increment=1,
                    outcome="final_training_channel_completed",
                )
            )

        # Model constructors use the global PyTorch random state.
        with _INITIALIZATION_LOCK, torch.random.fork_rng(devices=[]):
            cancellation.raise_if_requested()
            networks = make_networks(subset)

        model: TrainedModel
        if networks.surrogate is None:
            model = AutoencoderCollectionTrainer(trainer).fit(
                autoencoders=networks.autoencoders,
                data=subset,
                copy_models=False,
                cancellation=cancellation,
                on_channel_complete=channel_completed,
            )
        else:
            model = SurrogateModelTrainer(trainer).fit(
                model=networks.surrogate,
                data=subset,
                autoencoders=networks.fixed_autoencoders,
                point_batch_size=point_batch_size,
                cancellation=cancellation,
                on_channel_complete=channel_completed,
            )

        return _CompletedRun(subset, model, tuple(outcomes))

    pending: deque[Future[_CompletedRun]] = deque()
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="final-training"
    ) as executor:
        try:
            for count in range(1, worker_count + 1):
                pending.append(executor.submit(train_size, count))

            for count in range(1, total + 1):
                completed = pending.popleft().result()
                cancellation.raise_if_requested()
                save_run(completed.data, completed.model, completed.outcomes)

                next_count = count + worker_count
                if next_count <= total:
                    pending.append(executor.submit(train_size, next_count))

                if count == total:
                    return completed.model
                del completed
        except BaseException:
            cancellation.request()
            for future in pending:
                future.cancel()
            raise

    raise RuntimeError("Final training completed without a model.")
