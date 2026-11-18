"""Reuse compatible CSV rows without retaining results in memory."""

import csv
import logging
import math
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config.config_mcad_parameters import CSV_DECIMAL_PLACES, CSV_PARAMETERS
from src.modules.data_management.csv_io import write_row_in_csv
from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    is_compatible_metadata,
    prepare_result_csv,
    read_metadata,
)
from src.modules.runtime.cancellation import CancellationToken

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ResultMatch:
    source: str
    row_index: int
    values: Sequence[float]


class ResultCache:
    def __init__(
        self,
        csv_path: Path,
        expected_metadata: SimulationMetadata,
        cache_directory: Path,
        *,
        cancellation: CancellationToken | None = None,
    ) -> None:
        self.cancellation: CancellationToken = (
            cancellation if cancellation is not None else CancellationToken()
        )
        self.csv_path = csv_path
        self.expected_metadata = expected_metadata
        self.cache_directory = cache_directory
        self.sources: dict[str, Path] = {}

        candidates = set(cache_directory.glob("*.csv"))
        if csv_path.is_file():
            candidates.add(csv_path)

        for path in sorted({path.resolve() for path in candidates}):
            self.cancellation.raise_if_requested()

            try:
                if not is_compatible_metadata(read_metadata(path), expected_metadata):
                    logger.info(
                        "Skip incompatible simulation setup: %s",
                        path.name,
                    )
                    continue

                for _ in self._rows(path):
                    pass

            except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
                logger.warning("Skip result source %s: %s", path.name, error)
                continue

            self.sources[path.as_posix()] = path

    def _rows(
        self,
        path: Path,
    ) -> Generator[Sequence[float]]:
        self.cancellation.raise_if_requested()

        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter=";")

            if next(reader, None) != CSV_PARAMETERS:
                raise ValueError("CSV schema/order differs")

            for row_number, cells in enumerate(reader):
                if row_number % 256 == 0:
                    self.cancellation.raise_if_requested()

                if not cells:
                    continue

                if len(cells) != len(CSV_PARAMETERS):
                    raise ValueError("Wrong result width")

                values: Sequence[float] = [
                    float(cell.replace(",", ".")) for cell in cells
                ]

                if not all(math.isfinite(value) for value in values):
                    raise ValueError("CSV contains nonfinite values")

                yield values

    def prepare_output(self) -> None:
        prepare_result_csv(self.csv_path, self.expected_metadata)
        path = self.csv_path.resolve()
        self.sources[path.as_posix()] = path

    def find_known_result(
        self,
        parameters: dict[str, float],
    ) -> ResultMatch | None:
        columns: list[int] = [CSV_PARAMETERS.index(name) for name in parameters]
        target = np.asarray(
            tuple(parameters.values()),
            dtype=np.float64,
        )

        if not np.isfinite(target).all():
            raise ValueError("Nonfinite simulation parameters")

        relative_tolerance: float = 1e-10
        absolute_tolerance: float = 1e-9
        priority: tuple[int, float, float] | None = None

        for name in ("ShaftSpeed", "ReferenceKeFundamental"):
            if name in parameters:
                value: float = float(parameters[name])

                priority = (
                    CSV_PARAMETERS.index(name),
                    value,
                    absolute_tolerance + relative_tolerance * abs(value),
                )
                break

        destination: str = self.csv_path.resolve().as_posix()

        for source in sorted(
            self.sources,
            key=lambda key: (key != destination, key),
        ):
            for index, row in enumerate(self._rows(self.sources[source])):
                if priority is not None:
                    column, expected, tolerance = priority

                    if abs(row[column] - expected) > tolerance:
                        continue

                if np.allclose(
                    [row[column] for column in columns],
                    target,
                    rtol=relative_tolerance,
                    atol=absolute_tolerance,
                ):
                    return ResultMatch(
                        source=source,
                        row_index=index,
                        values=row,
                    )

        return None

    def append_result(
        self,
        values_row: Sequence[float],
    ) -> None:
        if len(values_row) != len(CSV_PARAMETERS):
            raise ValueError("Wrong result width")

        values = [
            float(f"{float(value):.{CSV_DECIMAL_PLACES}f}") for value in values_row
        ]

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite simulation result")

        write_row_in_csv(self.csv_path, values)
