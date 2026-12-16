"""Recreate a final training series from a saved optimization folder."""

import logging
from pathlib import Path

from src.config.config_logging import configure_application_logging
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_TRAINING_DATA
from src.config.training_settings import CombiLossGrid, parse_combi_loss_grid
from src.modules.application.final_training_export import FinalTrainingExport
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.data.pointwise import DEFAULT_POINT_BATCH_SIZE
from src.modules.neuronal_networks.model_data_io.fixed_autoencoders import (
    load_fixed_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    ModelCategory,
    make_model_path,
    resolve_model_directory,
)
from src.modules.neuronal_networks.model_data_io.raw_model_loading import load_raw_model
from src.modules.neuronal_networks.models.raw_networks import create_raw_networks
from src.modules.neuronal_networks.models.variants import ModelVariant
from src.modules.neuronal_networks.training.final_training_session import (
    run_final_training_session,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.plotting.fonts import require_arial
from src.modules.plotting.prediction_report import (
    create_prediction_report,
    load_prediction_report_checkpoint,
    load_prediction_report_data,
    report_model_variant,
)
from src.modules.plotting.training_size_report import create_training_size_report
from src.modules.plotting.training_size_report_run import find_training_size_directories
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import PipelineEvent
from src.modules.runtime.processes.resources import determine_number_of_kernels

logger = logging.getLogger(__name__)

_CATEGORIES: dict[ModelVariant, ModelCategory] = {
    "reference_map": "Reference_model",
    "reference_point": "Reference_model_pointwise",
    "combi": "Combi_model",
    "autoencoders": "AutoencoderCollections",
}


def _read_names(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Missing CSV filenames in {key}.")
    names: list[str] = []
    for name in value:
        if not isinstance(name, str):
            raise TypeError(f"Invalid CSV filename in {key}.")
        names.append(name)
    return tuple(names)


def _read_channel_seeds(value: object, seed: int) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != len(OUTPUT_NEURON_LIST):
        raise ValueError("Expected one selected trial per output channel.")

    seeds: list[int] = []
    for name, entry in zip(OUTPUT_NEURON_LIST, value, strict=True):
        if not isinstance(entry, dict) or entry.get("channel") != name:
            raise ValueError(f"Missing or out-of-order trial for {name}.")
        number = entry.get("trial_number")
        if not isinstance(number, int) or isinstance(number, bool) or number < 0:
            raise ValueError(f"Invalid trial number for {name}.")
        seeds.append((seed + number) % 2**32)

    return tuple(seeds)


def run_saved_final_training(
    model_folder: str | Path,
    workers: int,
    *,
    combi_loss_grid: CombiLossGrid | None = None,
    raw_model_path: Path | None = None,
) -> Path:

    configure_application_logging()
    require_arial()

    directory = resolve_model_directory(model_folder)
    saved_runs = find_training_size_directories(directory)
    if not saved_runs:
        raise ValueError(f"No evaluated training-size subfolders in {directory}.")

    _, last_directory = saved_runs[-1]
    _, evaluation = load_prediction_report_data(last_directory)
    checkpoint = load_prediction_report_checkpoint(last_directory, evaluation)
    variant = report_model_variant(checkpoint)
    metadata = dict(checkpoint["metrics"])
    seed = checkpoint["seed"]
    expected_hashes = dict(evaluation["source_hashes"])
    del evaluation, checkpoint

    raw_path = (
        directory / "RawModel.pt"
        if raw_model_path is None
        else resolve_model_directory(raw_model_path.parent) / raw_model_path.name
    )
    architecture = load_raw_model(raw_path)
    autoencoders = load_fixed_autoencoders(raw_path, architecture)
    training_names = _read_names(metadata.get("training_csvs"), "training_csvs")
    test_names = _read_names(metadata.get("test_csvs"), "test_csvs")
    data = DataLoader(PATH_TRAINING_DATA).load_many(
        training_names,
        test_names,
        excluded_test_machine_ids=(
            () if autoencoders is None else autoencoders.training_machine_ids()
        ),
    )
    if data.source_hashes != expected_hashes:
        raise ValueError("The training or test CSVs differ from the saved run.")
    if tuple(data.train.map_tensor.shape[1:-1]) != architecture.map_shape:
        raise ValueError("Dataset map dimensions differ from the raw architecture.")
    if autoencoders is not None:
        data = autoencoders.prepare_data(data, copy_data=False)

    config = metadata.get("training_config")
    if not isinstance(config, dict):
        raise TypeError("The checkpoint training configuration must be a dictionary.")

    effective_loss_grid: CombiLossGrid = parse_combi_loss_grid(
        config.get("combi_loss_grid", "small_map")
        if combi_loss_grid is None
        else combi_loss_grid
    )

    category: ModelCategory = _CATEGORIES[variant]
    if effective_loss_grid == "full_map":
        if variant != "combi" or autoencoders is None:
            raise ValueError(
                "Full-map training requires a combined RawModel and a combined "
                "training run as the configuration source."
            )
        category = "Combi_model_full_map"

    metadata["training_config"] = {
        **config,
        "combi_loss_grid": effective_loss_grid,
    }

    learning_rate = config.get("learning_rate")
    weight_decay = config.get("weight_decay")
    epochs = config.get("num_epochs")
    patience = config.get("patience")
    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or not isinstance(weight_decay, (int, float))
        or isinstance(weight_decay, bool)
        or not isinstance(epochs, int)
        or isinstance(epochs, bool)
        or not isinstance(patience, int)
        or isinstance(patience, bool)
    ):
        raise TypeError("Invalid saved training configuration.")

    point_batch_size = metadata.get("point_batch_size", DEFAULT_POINT_BATCH_SIZE)
    if (
        not isinstance(point_batch_size, int)
        or isinstance(point_batch_size, bool)
        or point_batch_size < 1
    ):
        raise ValueError("Invalid saved point batch size.")

    channel_seeds = _read_channel_seeds(metadata.get("search_trials"), seed)

    def make_trainer() -> NNTrainer:
        return NNTrainer(
            learning_rate=float(learning_rate),
            weight_decay=float(weight_decay),
            num_epochs=epochs,
            patience=patience,
            combi_loss_grid=effective_loss_grid,
        )

    autoencoder_seed = metadata.get("autoencoder_seed")

    worker_count = min(
        determine_number_of_kernels(workers),
        len(data.split_machine_ids["train"]),
    )
    exporter = FinalTrainingExport(
        root_model_path=make_model_path(category),
        seed=seed,
        autoencoders=autoencoders,
        autoencoder_seed=(
            autoencoder_seed
            if isinstance(autoencoder_seed, int)
            and not isinstance(autoencoder_seed, bool)
            else None
        ),
        final_training_workers=worker_count,
    )
    cancellation = CancellationToken()

    def log_progress(event: PipelineEvent) -> None:
        logger.info("%s", event.text)

    run_final_training_session(
        data=data,
        make_networks=lambda _: create_raw_networks(
            architecture,
            seed=seed,
            fixed_autoencoders=autoencoders,
            channel_seeds=channel_seeds,
        ),
        make_trainer=make_trainer,
        workers=worker_count,
        seed=seed,
        cancellation=cancellation,
        save_run=lambda subset, model, outcomes: exporter.save_run(
            subset, model, outcomes, metadata
        ),
        emit=log_progress,
        keep_target_scaling=autoencoders is not None,
        point_batch_size=point_batch_size,
    )
    output_directory = exporter.root_model_path.parent
    create_prediction_report(exporter.results[-1].model_directory)
    create_training_size_report(output_directory, variant, exporter.results)
    logger.info("Final training series saved: %s", output_directory)
    return output_directory
