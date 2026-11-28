"""Recreate the geometry analysis from a saved model evaluation."""

from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from src.config.config_paths import PATH_TRAINING_DATA
from src.modules.data_management.hashing import file_sha256
from src.modules.geometry.lambda_geometry import LambdaValues
from src.modules.geometry.parameter_schema import (
    GEOMETRY_AXIS_LABELS,
    GEOMETRY_INPUT_COLUMNS,
)
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.data.sources import normalize_filenames
from src.modules.neuronal_networks.evaluation.export import EvaluationBundle
from src.modules.neuronal_networks.model_data_io.checkpoint_metadata import (
    read_checkpoint_metadata,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    resolve_model_directory,
)
from src.modules.plotting.fonts import require_arial
from src.modules.plotting.training_data_analysis import create_training_data_analysis


def _recover_physical_geometry(
    directory: Path, evaluation: EvaluationBundle
) -> tuple[Tensor, Tensor]:
    model_path = directory / evaluation["model_filename"]
    if file_sha256(model_path) != evaluation["model_sha256"]:
        raise ValueError("Checkpoint differs from the saved evaluation.")

    metrics = read_checkpoint_metadata(model_path).get("metrics")
    if not isinstance(metrics, dict):
        raise TypeError("The old checkpoint has no CSV source information.")

    def source_names(key: str) -> tuple[str, ...]:
        names = metrics.get(key)
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError(f"The old checkpoint has no CSV list for {key}.")

        filenames = normalize_filenames(names)
        for name in filenames:
            expected_hash = evaluation["source_hashes"].get(name)
            path = PATH_TRAINING_DATA / name
            if (
                expected_hash is None
                or not path.is_file()
                or file_sha256(path) != expected_hash
            ):
                raise ValueError(f"Original CSV is missing or differs: {name}")
        return filenames

    data = DataLoader(PATH_TRAINING_DATA).load_many(
        source_names("training_csvs"), source_names("test_csvs")
    )

    for name in ("train", "test"):
        if data.split_machine_ids[name] != evaluation["splits"][name]["machine_ids"]:
            raise ValueError(f"CSV machine order differs from the saved {name} split.")

    train = data.train.physical_geometry
    test = data.test.physical_geometry
    if train is None or test is None:
        raise ValueError("The original CSVs contain no physical geometry.")

    return train, test


def replot_training_data_analysis(model_folder: str | Path) -> Path:
    require_arial()
    directory = resolve_model_directory(model_folder)
    evaluation = cast(
        EvaluationBundle,
        torch.load(
            directory / "evaluation.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        ),
    )

    splits = evaluation["splits"]
    train = splits["train"].get("physical_geometry")
    test = splits["test"].get("physical_geometry")
    if train is None or test is None:
        train, test = _recover_physical_geometry(directory, evaluation)
    elif evaluation.get("physical_geometry_columns") != list(GEOMETRY_INPUT_COLUMNS):
        raise ValueError(
            "Saved physical geometry columns differ from the current schema."
        )

    lambda_names = LambdaValues.columns()
    indices = [evaluation["feature_names"].index(name) for name in lambda_names]
    train_lambdas = splits["train"]["geometry_inputs"][:, indices].double()
    test_lambdas = splits["test"]["geometry_inputs"][:, indices].double()

    axis_labels = (
        *(GEOMETRY_AXIS_LABELS[name] for name in GEOMETRY_INPUT_COLUMNS),
        *lambda_names,
    )
    return create_training_data_analysis(
        directory,
        torch.cat((train, train_lambdas), dim=1),
        torch.cat((test, test_lambdas), dim=1),
        axis_labels,
    )
