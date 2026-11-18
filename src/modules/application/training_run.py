"""Load data, train a raw model and export its results."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from src.config.config_logging import (
    configure_application_logging,
)
from src.config.config_paths import (
    PATH_DATA_TRAINED_NN,
    PATH_TRAINING_DATA,
)
from src.config.training_settings import (
    LossFunction,
    RawTrainingSettings,
    TrainingSettings,
)
from src.modules.application.training_export import (
    save_training_result,
)
from src.modules.data_management.hashing import file_sha256
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.data.sources import (
    normalize_filenames,
    select_dataset_sources,
)
from src.modules.neuronal_networks.model_data_io.fixed_autoencoders import (
    load_fixed_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.raw_model_loading import (
    load_raw_model,
)
from src.modules.neuronal_networks.training.raw_training_pipeline import (
    RawTrainingPipeline,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import (
    PipelineCancelledError,
)

logger = logging.getLogger(__name__)


class TrainingArguments(argparse.Namespace):
    raw_model: Path | None
    csv: list[str] | None
    seed: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    create_reports: bool
    loss_function: LossFunction


def _parse_arguments(
    settings: RawTrainingSettings,
    argv: Sequence[str] | None,
) -> tuple[TrainingArguments, tuple[str, ...]]:
    parser = argparse.ArgumentParser(
        description=("Train networks from a raw-model architecture.")
    )

    parser.add_argument(
        "--raw-model",
        type=Path,
        default=settings.raw_model,
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        action="extend",
        default=None,
        metavar="FILE.csv",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.seed,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=settings.training.num_epochs,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=settings.training.patience,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=settings.training.learning_rate,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=settings.training.weight_decay,
    )
    parser.add_argument(
        "--loss-function",
        choices=("mse", "relative_squared"),
        default=settings.training.loss_function,
        help="Loss used for training and early stopping.",
    )
    parser.add_argument(
        "--no-reports",
        dest="create_reports",
        action="store_false",
        default=settings.create_reports,
    )

    args = TrainingArguments()
    parser.parse_args(argv, namespace=args)

    if args.raw_model is None:
        parser.error("Set raw_model in SETTINGS or pass --raw-model.")

    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer in [0, 2**32).")

    try:
        names = normalize_filenames(
            settings.training_csvs if args.csv is None else args.csv
        )

    except ValueError as error:
        parser.error(str(error))

    return args, names


def run_training(
    settings: RawTrainingSettings,
    argv: Sequence[str] | None = None,
) -> None:
    args, names = _parse_arguments(settings, argv)

    training = TrainingSettings(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        patience=args.patience,
        loss_function=args.loss_function,
    )

    trainer = NNTrainer(
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        num_epochs=training.num_epochs,
        patience=training.patience,
        loss_function=training.loss_function,
    )

    configure_application_logging()

    supplied_path = args.raw_model

    if supplied_path is None:
        raise RuntimeError("A raw-model path is required.")

    raw_model_path = (
        supplied_path
        if supplied_path.is_absolute()
        else PATH_DATA_TRAINED_NN / supplied_path
    ).resolve()

    raw_model_sha256 = file_sha256(raw_model_path)
    architecture = load_raw_model(raw_model_path)

    sources = select_dataset_sources(
        PATH_TRAINING_DATA,
        names,
    )

    data = DataLoader(PATH_TRAINING_DATA).load_many(
        sources.training,
        sources.test,
    )

    if tuple(data.train.map_tensor.shape[1:-1]) != architecture.map_shape:
        raise ValueError("Dataset map dimensions differ from the raw architecture.")

    fixed_autoencoders = load_fixed_autoencoders(
        raw_model_path,
        architecture,
    )

    from src.modules.gui.userinterface import MyUserInterface

    pipeline = RawTrainingPipeline(
        architecture=architecture,
        data=data,
        trainer=trainer,
        seed=args.seed,
        fixed_autoencoders=fixed_autoencoders,
        ui_factory=MyUserInterface,
    )

    data = pipeline.data

    logger.info(
        "Standalone training: raw_model=%s kind=%s",
        raw_model_path,
        architecture.model_kind,
    )

    try:
        trained = pipeline.start()

    except PipelineCancelledError:
        logger.info("Standalone training cancelled; no model exported.")
        return

    model_path = save_training_result(
        model=trained,
        data=data,
        sources=sources,
        training=training,
        seed=args.seed,
        raw_model_path=raw_model_path,
        raw_model_sha256=raw_model_sha256,
        fixed_autoencoders=fixed_autoencoders,
    )

    del trained, pipeline, data, fixed_autoencoders, trainer

    if args.create_reports:
        from src.modules.plotting.prediction_report import (
            create_prediction_report,
        )
        from src.modules.plotting.prediction_results import (
            plot_prediction_results,
        )

        logger.info(
            "Training plots saved: %s",
            plot_prediction_results(model_path.parent),
        )
        logger.info(
            "Training report saved: %s",
            create_prediction_report(model_path.parent),
        )
