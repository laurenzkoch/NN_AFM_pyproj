import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import optuna

from src.config.config_logging import configure_application_logging
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_TRAINING_DATA
from src.config.optimization_settings import OptimizationSettings
from src.config.training_settings import LossFunction
from src.modules.data_management.json_types import JSONValue
from src.modules.neuronal_networks.data.sources import (
    DatasetSources,
    normalize_filenames,
    select_dataset_sources,
)
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.evaluation.export import (
    save_evaluation,
)
from src.modules.neuronal_networks.evaluation.prediction import (
    evaluate_surrogate,
)
from src.modules.neuronal_networks.model_data_io.autoencoder_io import (
    load_autoencoders,
    save_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.model_io import (
    save_bundle,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    make_model_path,
)
from src.modules.neuronal_networks.model_data_io.raw_model_export import (
    save_raw_model,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.surrogate import SurrogateModel
from src.modules.neuronal_networks.optimization.optimization_pipline import (
    OptimizationPipline,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.runtime.cancellation import PipelineCancelledError

logger = logging.getLogger(__name__)


class OptimizationArguments(argparse.Namespace):
    max_layer: int
    max_neuron: int
    unit_step: int
    csv: list[str] | None
    seed: int
    trials: int
    worker_timeout: float | None
    network_type: NetworkType
    autoencoders: Path | None
    resume_study: list[tuple[str, str]] | None
    workers: int
    point_batch_size: int | None
    loss_function: LossFunction


class TrainingConfig(TypedDict):
    learning_rate: float
    weight_decay: float
    num_epochs: int
    patience: int
    loss_function: LossFunction


def _search_metrics(
    pipeline: OptimizationPipline,
) -> list[JSONValue]:
    entries: list[JSONValue] = []
    for result in pipeline.optimization_results:
        layers: list[int] = [value for value in result.architecture.layers]

        entry: dict[str, JSONValue] = {
            "channel": OUTPUT_NEURON_LIST[result.channel_index],
            "network_type": result.architecture.network_type,
            "layers": layers,
            "latent_dim": result.architecture.latent_dim,
            "trial_number": result.trial_number,
            "validation_loss": result.validation_loss,
        }
        entries.append(entry)

    return entries


def _parse_resume_study(value: str) -> tuple[str, str]:
    channel, separator, study_name = value.partition("=")

    if not separator or channel not in OUTPUT_NEURON_LIST:
        raise argparse.ArgumentTypeError(
            "Expected CHANNEL=STUDY_HASH; valid channels: "
            + ", ".join(OUTPUT_NEURON_LIST)
        )

    if len(study_name) != 64 or any(
        character not in "0123456789abcdef" for character in study_name
    ):
        raise argparse.ArgumentTypeError(
            "STUDY_HASH must be a 64-character lowercase hash."
        )

    return channel, study_name


def run_optimization(
    settings: OptimizationSettings,
    argv: Sequence[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max_layer",
        type=int,
        default=settings.max_layers,
    )
    parser.add_argument(
        "--max_neuron",
        type=int,
        default=settings.max_neurons,
    )
    parser.add_argument(
        "--unit_step",
        type=int,
        default=settings.unit_step,
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        action="extend",
        default=None,
        metavar="FILE.csv",
        help=("Training CSV filenames; repeat --csv or provide several names."),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.seed,
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=settings.trials_per_worker,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=settings.workers,
    )
    parser.add_argument(
        "--worker-timeout",
        type=float,
        default=settings.worker_timeout_seconds,
    )
    parser.add_argument(
        "--loss-function",
        choices=("mse", "relative_squared"),
        default=settings.training.loss_function,
        help="Loss used for training, early stopping and trial ranking.",
    )
    parser.add_argument(
        "--network-type",
        choices=("MLP", "CNN"),
        default=settings.network_type,
    )
    parser.add_argument(
        "--point-batch-size",
        type=int,
        default=settings.point_batch_size,
        metavar="N",
        help="Enable the pointwise reference model with N points per batch.",
    )
    parser.add_argument(
        "--autoencoders",
        type=Path,
        default=settings.autoencoders,
    )
    parser.add_argument(
        "--resume-study",
        type=_parse_resume_study,
        action="append",
        default=None,
        metavar="CHANNEL=STUDY_HASH",
        help=("Resume an existing study; repeat for additional channels."),
    )

    args = OptimizationArguments()
    parser.parse_args(argv, namespace=args)

    try:
        training_filenames: tuple[str, ...] = normalize_filenames(
            settings.training_csvs if args.csv is None else args.csv
        )

    except ValueError as error:
        parser.error(str(error))

    if args.workers < 1:
        parser.error("--workers must be positive.")

    if args.network_type == "CNN" and args.autoencoders is not None:
        parser.error("--autoencoders can only be combined with --network-type MLP.")

    if args.point_batch_size is not None:
        if type(args.point_batch_size) is not int or args.point_batch_size < 1:
            parser.error("--point-batch-size must be a positive integer.")

        if args.network_type != "MLP" or args.autoencoders is not None:
            parser.error(
                "Pointwise optimization requires network_type='MLP' "
                "and autoencoders=None."
            )

    resume_studies: dict[str, str] = {}

    resume_entries: tuple[tuple[str, str], ...] = (
        settings.resume_studies
        if args.resume_study is None
        else tuple(args.resume_study)
    )

    for channel, study_name in resume_entries:
        try:
            channel, study_name = _parse_resume_study(f"{channel}={study_name}")
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))

        if channel in resume_studies:
            parser.error(f"--resume-study specified twice for channel {channel}.")

        resume_studies[channel] = study_name

    configure_application_logging()
    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)
    optuna.logging.disable_default_handler()
    optuna.logging.enable_propagation()

    autoencoders: AutoencoderCollection | None = None
    cnn_training_config: JSONValue = None
    cnn_seed: int | None = None

    if args.autoencoders is not None:
        loaded_collection, loaded_checkpoint = load_autoencoders(args.autoencoders)

        autoencoders = loaded_collection
        cnn_training_config = loaded_checkpoint["metrics"].get("training_config")
        cnn_seed = loaded_checkpoint["seed"]

        del loaded_checkpoint, loaded_collection

    selected_sources: DatasetSources = select_dataset_sources(
        directory=PATH_TRAINING_DATA,
        training_filenames=training_filenames,
    )

    test_filenames: tuple[str, ...] = selected_sources.test

    logger.info(
        "Training/validation sources (%d): %s",
        len(selected_sources.training),
        ", ".join(selected_sources.training),
    )
    logger.info(
        "Optimization type: %s, point_batch_size=%s",
        args.network_type,
        args.point_batch_size,
    )

    training: TrainingConfig = {
        "learning_rate": settings.training.learning_rate,
        "weight_decay": settings.training.weight_decay,
        "num_epochs": settings.training.num_epochs,
        "patience": settings.training.patience,
        "loss_function": args.loss_function,
    }

    search_space: NetworkSearchSpace = NetworkSearchSpace(
        max_num_layers=args.max_layer,
        max_num_units_per_layer=args.max_neuron,
        unit_step=args.unit_step,
        min_latent_dim=settings.min_latent_dim,
        max_latent_dim=settings.max_latent_dim,
        latent_step=settings.latent_step,
    )

    from src.modules.gui.userinterface import MyUserInterface

    pipeline: OptimizationPipline = OptimizationPipline(
        training_filenames=selected_sources.training,
        network_type=args.network_type,
        search_space=search_space,
        test_filenames=test_filenames,
        n_trials=args.trials,
        num_kernel=args.workers,
        seed=args.seed,
        worker_timeout_seconds=args.worker_timeout,
        autoencoders=autoencoders,
        ui_factory=MyUserInterface,
        resume_studies=resume_studies,
        point_batch_size=args.point_batch_size,
        **training,
    )

    test_filenames = tuple(
        name for name in selected_sources.test if name in pipeline.data.source_hashes
    )

    selected_sources = DatasetSources(
        training=selected_sources.training,
        test=test_filenames,
    )

    logger.info(
        "Independent test sources retained (%d): %s",
        len(test_filenames),
        ", ".join(test_filenames) or "none",
    )

    try:
        trained: SurrogateModel | AutoencoderCollection = pipeline.start()
    except PipelineCancelledError:
        return

    data: TrainValidationTestDataTensors = pipeline.data

    metrics: dict[str, JSONValue] = {
        "training_csvs": [name for name in selected_sources.training],
        "test_csvs": [name for name in selected_sources.test],
        "search_trials": _search_metrics(pipeline),
        "training_config": {
            "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"],
            "num_epochs": training["num_epochs"],
            "patience": training["patience"],
            "loss_function": training["loss_function"],
        },
    }

    if args.point_batch_size is not None:
        metrics["point_batch_size"] = args.point_batch_size

    model_path: Path
    if isinstance(trained, AutoencoderCollection):
        model_path = make_model_path("AutoencoderCollections")

        save_autoencoders(
            path=model_path,
            collection=trained,
            metrics=metrics,
            seed=args.seed,
            copy_tensors=False,
        )

    else:
        if trained.pointwise:
            model_path = make_model_path("Reference_model_pointwise")
        elif autoencoders is not None:
            model_path = make_model_path("Combi_model")
        else:
            model_path = make_model_path("Reference_model")

        metrics["final_validation"] = evaluate_surrogate(
            trained,
            data.validation,
            data.target_denominator,
            map_axes=data.map_axes,
        )
        metrics["final_test"] = (
            evaluate_surrogate(
                trained,
                data.test,
                data.target_denominator,
                map_axes=data.map_axes,
            )
            if data.test is not None
            else None
        )

        if cnn_seed is not None:
            metrics["autoencoder_training_config"] = cnn_training_config
            metrics["autoencoder_seed"] = cnn_seed

        save_bundle(
            path=model_path,
            model=trained,
            data=data,
            metrics=metrics,
            seed=args.seed,
            autoencoders=autoencoders,
            copy_tensors=False,
        )

    save_raw_model(
        path=model_path.with_name("RawModel.json"),
        model=trained,
        data=data,
        autoencoders=autoencoders,
        seed=(cnn_seed if cnn_seed is not None else args.seed),
    )

    evaluation_path: Path = save_evaluation(
        model_path=model_path,
        model=trained,
        data=data,
    )

    del trained, data, pipeline, autoencoders

    from src.modules.plotting.prediction_report import (
        create_prediction_report,
    )
    from src.modules.plotting.prediction_results import (
        plot_prediction_results,
    )

    plot_directory: Path = plot_prediction_results(model_path.parent)
    report_path: Path = create_prediction_report(model_path.parent)

    logger.info("Evaluation data saved: %s", evaluation_path)
    logger.info("Plots saved: %s", plot_directory)
    logger.info("Report saved: %s", report_path)

    logger.info(
        "Metrics:\n%s",
        json.dumps(
            metrics,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
    )
