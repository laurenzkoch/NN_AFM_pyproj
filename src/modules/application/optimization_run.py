import argparse
import json
import logging
from pathlib import Path
from typing import TypedDict

import optuna
import torch
from collections.abc import Sequence
from src.config.config_logging import configure_application_logging
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_TRAINING_DATA
from modules.neuronal_networks.data.sources import (
    discover_test_sources,
)
from modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.model_data_io.autoencoder_io import (
    AutoencoderCollectionCheckpoint,
    load_autoencoders,
    save_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.evaluation_io import (
    save_evaluation,
)
from src.modules.neuronal_networks.model_data_io.model_io import (
    JSONValue,
    load_bundle,
    save_bundle,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    make_model_path,
)
from src.modules.neuronal_networks.optimization.optimization_pipline import (
    OptimizationPipline,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.neuronal_networks.models.surrogate import SurrogateModel
from src.modules.neuronal_networks.testing import evaluate_surrogate
from src.config.optimization_settings import OptimizationSettings
from modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.runtime.cancellation import PipelineCancelledError

logger = logging.getLogger(__name__)


class OptimizationArguments(argparse.Namespace):
    max_layer: int
    max_neuron: int
    unit_step: int
    csv: str
    seed: int
    trials: int
    worker_timeout: float | None
    network_type: NetworkType
    autoencoders: Path | None
    resume_study: list[tuple[str, str]] | None
    workers: int


class TrainingConfig(TypedDict):
    learning_rate: float
    weight_decay: float
    num_epochs: int
    patience: int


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
            "validation_mse": result.mse,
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
            character not in "0123456789abcdef"
            for character in study_name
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
        default=settings.training_csv,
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
        "--network-type",
        choices=("MLP", "CNN"),
        default=settings.network_type,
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
        help=(
            "Resume an existing study; "
            "repeat for additional channels."
        ),
    )

    args = OptimizationArguments()
    parser.parse_args(argv, namespace=args)

    if not args.csv.strip():
        parser.error(
            "Set training_csv in SETTINGS or pass --csv."
        )

    if args.workers < 1:
        parser.error("--workers must be positive.")

    if (
            args.network_type == "CNN"
            and args.autoencoders is not None
    ):
        parser.error(
            "--autoencoders can only be combined "
            "with --network-type MLP."
        )

    resume_studies: dict[str, str] = {}

    resume_entries: tuple[tuple[str, str], ...] = (
        settings.resume_studies
        if args.resume_study is None
        else tuple(args.resume_study)
    )

    for channel, study_name in resume_entries:
        try:
            channel, study_name = _parse_resume_study(
                f"{channel}={study_name}"
            )
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))

        if channel in resume_studies:
            parser.error(
                "--resume-study specified twice "
                f"for channel {channel}."
            )

        resume_studies[channel] = study_name

    configure_application_logging()
    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)
    optuna.logging.disable_default_handler()
    optuna.logging.enable_propagation()

    autoencoders: AutoencoderCollection | None = None
    cnn_checkpoint: AutoencoderCollectionCheckpoint | None = None
    cnn_training_source_hash: str | None = None

    if args.autoencoders is not None:
        loaded_collection, loaded_checkpoint = load_autoencoders(args.autoencoders)

        training_source: JSONValue = loaded_checkpoint["metrics"].get("training_csv")

        if not isinstance(training_source, str):
            raise ValueError("The CNN collection does not identify its training CSV.")

        cnn_training_source_hash = loaded_collection.source_hashes.get(training_source)

        if cnn_training_source_hash is None:
            raise ValueError("The CNN training CSV has no saved source hash.")

        autoencoders = loaded_collection
        cnn_checkpoint = loaded_checkpoint

    test_filenames: tuple[str, ...] = discover_test_sources(
        directory=PATH_TRAINING_DATA,
        training_filename=args.csv,
        excluded_source_hash=cnn_training_source_hash,
    )

    logger.info("Training/validation source: %s", args.csv)
    logger.info("Optimization type: %s", args.network_type)
    logger.info(
        "Automatically selected test sources (%d): %s",
        len(test_filenames),
        ", ".join(test_filenames) or "none",
    )

    training: TrainingConfig = {
        "learning_rate": settings.training.learning_rate,
        "weight_decay": settings.training.weight_decay,
        "num_epochs": settings.training.num_epochs,
        "patience": settings.training.patience,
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
        csv_file=args.csv,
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
        **training,
    )

    try:
        trained: SurrogateModel | AutoencoderCollection = (
            pipeline.start()
        )
    except PipelineCancelledError:
        return

    data: TrainValidationTestDataTensors = pipeline.data

    metrics: dict[str, JSONValue] = {
        "training_csv": args.csv,
        "search_trials": _search_metrics(pipeline),
        "training_config": {
            "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"],
            "num_epochs": training["num_epochs"],
            "patience": training["patience"],
        },
    }

    model_path: Path
    restored: SurrogateModel | AutoencoderCollection
    if isinstance(trained, AutoencoderCollection):
        model_path = make_model_path("AutoencoderCollections")

        save_autoencoders(
            path=model_path,
            collection=trained,
            metrics=metrics,
            seed=args.seed,
        )

        restored_collection, _ = load_autoencoders(model_path)

        with torch.no_grad():
            for channel_index, (original_cnn, restored_cnn) in enumerate(
                    zip(
                        trained.autoencoders,
                        restored_collection.autoencoders,
                        strict=True,
                    )
            ):
                reference_map: torch.Tensor = data.validation.map_tensor[
                    ..., channel_index: channel_index + 1
                ]

                torch.testing.assert_close(
                    original_cnn(reference_map),
                    restored_cnn(reference_map),
                )

        restored = restored_collection
    else:
        model_path = make_model_path(
            "Reference_model" if autoencoders is None else "Combi_model"
        )

        metrics["final_validation"] = evaluate_surrogate(
            trained,
            data.validation,
            data.target_denominator,
        )
        metrics["final_test"] = (
            evaluate_surrogate(
                trained,
                data.test,
                data.target_denominator,
            )
            if data.test is not None
            else None
        )

        if cnn_checkpoint is not None:
            metrics["autoencoder_training_config"] = cnn_checkpoint["metrics"].get(
                "training_config"
            )
            metrics["autoencoder_seed"] = cnn_checkpoint["seed"]

        save_bundle(
            path=model_path,
            model=trained,
            data=data,
            metrics=metrics,
            seed=args.seed,
            autoencoders=autoencoders,
        )

        restored_model, _ = load_bundle(model_path)

        torch.testing.assert_close(
            trained.get_prediction(data.validation.geometry_tensor),
            restored_model.get_prediction(data.validation.geometry_tensor),
        )

        restored = restored_model

    evaluation_path: Path = save_evaluation(
        model_path=model_path,
        model=restored,
        data=data,
    )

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
