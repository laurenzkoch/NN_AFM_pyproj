"""Recreate the training-size report from saved models and evaluations."""

import logging
import re
from pathlib import Path

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.application.final_training_export import (
    TrainingSizeResult,
    read_r2_per_channel,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    resolve_model_directory,
)
from src.modules.neuronal_networks.models.variants import ModelVariant
from src.modules.neuronal_networks.training.monitoring import TrainingOutcome
from src.modules.plotting.prediction_report import (
    load_prediction_report_checkpoint,
    load_prediction_report_data,
    report_model_variant,
)
from src.modules.plotting.training_size_report import create_training_size_report

logger = logging.getLogger(__name__)

_MACHINE_DIRECTORY = re.compile(r"([0-9]{4,})_machines")


def find_training_size_directories(directory: Path) -> list[tuple[int, Path]]:
    """Return completed evaluation directories in numeric machine-count order."""
    runs: list[tuple[int, Path]] = []
    for child in directory.iterdir():
        match = _MACHINE_DIRECTORY.fullmatch(child.name)
        if match is None or not child.is_dir():
            continue

        if not (child / "evaluation.pt").is_file():
            logger.warning("Skipping training run without evaluation: %s", child)
            continue

        runs.append((int(match.group(1)), child))

    return sorted(runs, key=lambda run: run[0])


def _read_channels(value: object) -> tuple[TrainingOutcome, ...]:
    channel_names = tuple(OUTPUT_NEURON_LIST)
    if not isinstance(value, list) or len(value) != len(channel_names):
        raise ValueError("Expected training statistics for every output channel.")

    outcomes: list[TrainingOutcome] = []
    for name, item in zip(channel_names, value, strict=True):
        if not isinstance(item, dict) or item.get("name") != name:
            raise ValueError(f"Missing or out-of-order training statistics: {name}")

        duration = item.get("duration_seconds")
        epochs = item.get("completed_epochs")
        stopped_early = item.get("stopped_early")

        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or isinstance(epochs, bool)
            or not isinstance(epochs, int)
            or not isinstance(stopped_early, bool)
        ):
            raise TypeError(f"Invalid training statistics for channel: {name}")

        outcomes.append(TrainingOutcome(float(duration), epochs, stopped_early))

    return tuple(outcomes)


def replot_training_size_report(model_folder: str | Path) -> Path:
    """Read the completed training sizes and recreate the report in their parent."""
    directory = resolve_model_directory(model_folder)
    directories = find_training_size_directories(directory)
    if not directories:
        raise ValueError(f"No completed NNNN_machines subdirectories in {directory}")

    variant: ModelVariant | None = None
    runs: list[TrainingSizeResult] = []

    for expected_count, child in directories:
        _, evaluation = load_prediction_report_data(child)
        checkpoint = load_prediction_report_checkpoint(child, evaluation)

        metrics = checkpoint["metrics"]
        count = len(evaluation["splits"]["train"]["machine_ids"])
        if count != expected_count or metrics.get("training_machine_count") != count:
            raise ValueError(f"Inconsistent training machine count in {child}")

        current_variant = report_model_variant(checkpoint)
        if variant is not None and current_variant != variant:
            raise ValueError(f"Mixed model variants in {directory}")
        variant = current_variant

        test_metrics = evaluation["splits"]["test"]["metrics"]
        runs.append(
            TrainingSizeResult(
                machine_count=count,
                model_directory=child,
                test_r2=read_r2_per_channel(test_metrics["r2_per_channel"]),
                train_r2=read_r2_per_channel(
                    evaluation["splits"]["train"]["metrics"]["r2_per_channel"]
                ),
                channels=_read_channels(metrics.get("channel_training")),
            )
        )

    if variant is None:
        raise RuntimeError("No training-size model variant was loaded.")

    output = create_training_size_report(directory, variant, runs)
    logger.info("Training-size report saved: %s", output)
    return output
