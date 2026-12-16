"""Select training and independent test CSV sources from one directory."""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.modules.data_management.hashing import file_sha256
from src.modules.data_management.map_grid import MapGrid
from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    is_compatible_metadata,
    read_metadata,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DatasetSources:
    training: tuple[str, ...]
    test: tuple[str, ...]

    def retain_loaded(self, source_names: Collection[str]) -> DatasetSources:
        return DatasetSources(
            training=tuple(name for name in self.training if name in source_names),
            test=tuple(name for name in self.test if name in source_names),
        )


def normalize_filenames(
    filenames: str | Sequence[str],
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    names: tuple[str, ...] = (
        (filenames,) if isinstance(filenames, str) else tuple(filenames)
    )

    if not names and not allow_empty:
        raise ValueError("At least one training CSV must be specified.")

    for name in names:
        if (
            not isinstance(name, str)
            or not name.strip()
            or "/" in name
            or "\\" in name
            or Path(name).suffix.lower() != ".csv"
        ):
            raise ValueError("Use CSV filenames without a directory.")

    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Each CSV source must be listed once.")

    return names


def _read_source_metadata(
    path: Path,
) -> SimulationMetadata:
    try:
        return read_metadata(path)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        raise ValueError(
            f"Invalid dataset source metadata: {path.name}: {error}"
        ) from error


def validate_source_metadata(
    directory: Path,
    filenames: tuple[str, ...],
) -> SimulationMetadata:
    names = normalize_filenames(filenames)

    for name in names:
        path = directory / name

        if not path.is_file():
            raise FileNotFoundError(path)

    reference = _read_source_metadata(directory / names[0])

    if not is_compatible_metadata(
        reference,
        reference,
    ):
        raise ValueError(f"Training metadata needs explicit migration: {names[0]}")

    for name in names[1:]:
        candidate = _read_source_metadata(directory / name)

        if not is_compatible_metadata(
            candidate,
            reference,
        ):
            raise ValueError(f"Incompatible dataset source metadata: {name}")

    return reference


def select_dataset_sources(
    directory: Path,
    training_filenames: str | Sequence[str],
    *,
    test_filenames: str | Sequence[str] | None = None,
) -> DatasetSources:
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    training = normalize_filenames(training_filenames)

    training_paths = {(directory / name).resolve() for name in training}

    if len(training_paths) != len(training):
        raise ValueError("Training CSV sources must identify distinct files.")

    if test_filenames is None:
        test = tuple(
            path.name
            for path in sorted(
                directory.iterdir(),
                key=lambda path: path.name.casefold(),
            )
            if path.is_file()
            and path.suffix.lower() == ".csv"
            and path.resolve() not in training_paths
        )
    else:
        test = normalize_filenames(test_filenames, allow_empty=True)

    if not test:
        if test_filenames is None:
            raise ValueError(f"No test CSV found in {directory}.")
        raise ValueError("At least one test CSV must be specified.")

    test_paths = {(directory / name).resolve() for name in test}
    if len(test_paths) != len(test):
        raise ValueError("Test CSV sources must identify distinct files.")

    if training_paths.intersection(test_paths):
        raise ValueError("Training and test CSVs must be different files.")

    reference = validate_source_metadata(directory, (*training, *test))

    grid = MapGrid.from_payload(reference["payload"].get("map_grid"))

    logger.info(
        "Dataset source candidates: training=%s test=%s map_grid=%r",
        training,
        test,
        grid.to_payload(),
    )

    return DatasetSources(
        training=training,
        test=test,
    )


def discover_test_sources(
    directory: Path,
    training_filename: str,
    *,
    excluded_source_hash: str | None = None,
) -> tuple[str, ...]:
    """Compatibility entry point for callers selecting one training CSV."""
    selected = select_dataset_sources(
        directory,
        training_filename,
    )

    if excluded_source_hash is not None:
        for name in selected.test:
            if file_sha256(directory / name) == excluded_source_hash:
                raise ValueError(
                    "A CNN pretraining source would be used "
                    "as independent test data: "
                    f"{name}. Include it in the training selection."
                )

    return selected.test
