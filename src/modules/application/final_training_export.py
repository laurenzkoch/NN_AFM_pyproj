"""Save models and scalar measurements for the final training series."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.data_management.json_types import JSONValue
from src.modules.neuronal_networks.data.tensors import TrainTestDataTensors
from src.modules.neuronal_networks.evaluation.export import (
    EvaluationBundle,
    save_evaluation,
)
from src.modules.neuronal_networks.model_data_io.autoencoder_io import save_autoencoders
from src.modules.neuronal_networks.model_data_io.model_io import save_bundle
from src.modules.neuronal_networks.model_data_io.raw_model_export import save_raw_model
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.surrogate import SurrogateModel
from src.modules.neuronal_networks.training.monitoring import TrainingOutcome

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingSizeResult:
    machine_count: int
    model_directory: Path
    test_r2: tuple[float | None, ...]
    train_r2: tuple[float | None, ...]
    channels: tuple[TrainingOutcome, ...]
    seed: int
    test_machine_count: int
    final_training_workers: int | None = None
    torch_threads_per_operation: int | None = None


def read_r2_per_channel(value: object) -> tuple[float | None, ...]:
    if not isinstance(value, list) or len(value) != len(OUTPUT_NEURON_LIST):
        raise ValueError("Expected one test R² value per output channel.")

    scores: list[float | None] = []
    for score in value:
        if score is None:
            scores.append(None)
        elif isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError("Expected a numeric R² value.")
        else:
            scores.append(float(score))

    return tuple(scores)


@dataclass(slots=True)
class FinalTrainingExport:
    root_model_path: Path
    seed: int
    autoencoders: AutoencoderCollection | None
    autoencoder_seed: int | None
    final_training_workers: int | None = None
    results: list[TrainingSizeResult] = field(default_factory=list, init=False)

    def save_run(
        self,
        data: TrainTestDataTensors,
        model: SurrogateModel | AutoencoderCollection,
        channels: tuple[TrainingOutcome, ...],
        metadata: dict[str, JSONValue],
    ) -> None:
        count = len(data.split_machine_ids["train"])
        if count != len(self.results) + 1:
            raise ValueError("Final training runs must be saved in increasing size.")
        if len(channels) != len(OUTPUT_NEURON_LIST):
            raise ValueError("Expected training statistics for every channel.")

        root = self.root_model_path.parent
        if count == 1:
            save_raw_model(
                path=root / "RawModel.pt",
                model=model,
                data=data,
                autoencoders=self.autoencoders,
                seed=self.seed
                if self.autoencoder_seed is None
                else self.autoencoder_seed,
            )

        model_path = root / f"{count:04d}_machines" / self.root_model_path.name
        channel_metrics: list[JSONValue] = []
        for channel_name, outcome in zip(OUTPUT_NEURON_LIST, channels, strict=True):
            channel_metrics.append(
                {
                    "name": channel_name,
                    "duration_seconds": outcome.duration_seconds,
                    "completed_epochs": outcome.completed_epochs,
                    "stopped_early": outcome.stopped_early,
                }
            )

        metrics: dict[str, JSONValue] = {
            **metadata,
            "training_machine_count": count,
            "channel_training": channel_metrics,
        }
        torch_threads = torch.get_num_threads()
        metrics["final_training_workers"] = self.final_training_workers
        metrics["torch_threads_per_operation"] = torch_threads

        if isinstance(model, AutoencoderCollection):
            save_autoencoders(
                path=model_path,
                collection=model,
                metrics=metrics,
                seed=self.seed,
                copy_tensors=False,
            )
        else:
            save_bundle(
                path=model_path,
                model=model,
                data=data,
                metrics=metrics,
                seed=self.seed,
                autoencoders=self.autoencoders,
                copy_tensors=False,
            )

        evaluation_path = save_evaluation(model_path, model, data)
        evaluation = cast(
            EvaluationBundle,
            torch.load(
                evaluation_path, map_location="cpu", weights_only=True, mmap=True
            ),
        )
        splits = evaluation["splits"]
        self.results.append(
            TrainingSizeResult(
                machine_count=count,
                model_directory=model_path.parent,
                test_r2=read_r2_per_channel(
                    splits["test"]["metrics"]["r2_per_channel"]
                ),
                train_r2=read_r2_per_channel(
                    splits["train"]["metrics"]["r2_per_channel"]
                ),
                channels=channels,
                seed=self.seed,
                test_machine_count=len(splits["test"]["machine_ids"]),
                final_training_workers=self.final_training_workers,
                torch_threads_per_operation=torch_threads,
            )
        )
        logger.info("Final training saved: machines=%d path=%s", count, model_path)
