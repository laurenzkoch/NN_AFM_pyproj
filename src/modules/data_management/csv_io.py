import csv
import logging
import math
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pandas as pd

from src.config.config_mcad_parameters import CSV_DECIMAL_PLACES, CSV_PARAMETERS

logger = logging.getLogger(__name__)


def create_csv_file(path: Path, columns_list: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        logger.warning("CSV file already existing. File will not be overwritten.")
        return

    with open(path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=";", quotechar='"')
        writer.writerow(columns_list)


def import_data_from_csv(path_file: Path) -> pd.DataFrame:
    data_df = pd.read_csv(path_file, encoding="utf-8", sep=";", decimal=",")
    return data_df


def iter_result_csv_rows(
    path: Path,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[list[float]]:
    if check_cancelled is not None:
        check_cancelled()

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter=";")

        if next(reader, None) != CSV_PARAMETERS:
            raise ValueError("CSV schema/order differs")

        for row_number, cells in enumerate(reader):
            if check_cancelled is not None and row_number % 256 == 0:
                check_cancelled()

            if not cells:
                continue

            if len(cells) != len(CSV_PARAMETERS):
                raise ValueError("Wrong result width")

            values = [float(cell.replace(",", ".")) for cell in cells]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("CSV contains nonfinite values")

            yield values


def write_row_in_csv(path_results: Path, value_row: Iterable[float]) -> None:
    with open(path_results, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=";", quotechar='"')
        formatted_value_row = [
            f"{float(value):.{CSV_DECIMAL_PLACES}f}".replace(".", ",")
            for value in value_row
        ]
        writer.writerow(formatted_value_row)


def write_from_csv_in_csv(
    input_folder: Path,
    output_file: Path,
) -> None:
    csv_files = sorted(input_folder.glob(pattern="*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_folder}")

    with open(output_file, mode="a", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile, delimiter=";", quotechar='"')

        for csv_file in csv_files:
            with open(csv_file, newline="", encoding="utf-8") as infile:
                reader = csv.reader(infile, delimiter=";", quotechar='"')

                for row in reader:
                    writer.writerow(row)
