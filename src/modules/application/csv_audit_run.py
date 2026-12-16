"""Audit simulation CSVs and write a one-page folder report."""

import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import shorten

import matplotlib as mpl
from matplotlib.figure import Figure

from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    is_compatible_metadata,
    read_metadata,
    validate_result_csv,
)
from src.modules.neuronal_networks.data.loading import DataLoader, MachineMapCounts
from src.modules.neuronal_networks.data.sources import normalize_filenames
from src.modules.plotting.fonts import require_arial
from src.modules.plotting.prediction_base import PREDICTION_STYLE

logger = logging.getLogger(__name__)

_DATA_ERRORS = (OSError, ValueError, TypeError, KeyError)


@dataclass(frozen=True, slots=True)
class CsvCheck:
    filename: str
    metadata_status: str
    counts: MachineMapCounts | None
    detail: str


def _check_file(
    path: Path,
    metadata: SimulationMetadata | None,
    metadata_error: str,
    reference: SimulationMetadata | None,
    loader: DataLoader,
) -> CsvCheck:
    if metadata is None:
        status = "Ungültig / fehlt"
    elif not is_compatible_metadata(metadata, metadata):
        status = "Ohne gültiges Raster"
    elif reference is not None and is_compatible_metadata(metadata, reference):
        status = "Kompatibel"
    else:
        status = "Abweichend" if reference is not None else "Ohne Referenz"

    if metadata is None or not is_compatible_metadata(metadata, metadata):
        try:
            validate_result_csv(path)
        except _DATA_ERRORS as exc:
            detail = f"{metadata_error} CSV-Fehler: {exc}".strip()
        else:
            detail = metadata_error or "Kennfeldprüfung ohne gültiges Raster offen."
        return CsvCheck(path.name, status, None, detail)

    try:
        counts = loader.inspect_source(path.name, metadata)
    except _DATA_ERRORS as exc:
        return CsvCheck(path.name, status, None, f"CSV-Fehler: {exc}")

    return CsvCheck(path.name, status, counts, "")


def _write_report(
    directory: Path,
    reference_name: str | None,
    checks: list[CsvCheck],
) -> Path:
    require_arial()
    output = directory / "csv_pruefbericht.pdf"
    measured = [check.counts for check in checks if check.counts is not None]

    # Keep one page and extend its height when more rows need to fit.
    height = max(8.27, 3.0 + 0.26 * len(checks))
    with mpl.rc_context(rc=PREDICTION_STYLE):
        figure = Figure(figsize=(11.69, height), layout="none")
        figure.text(0.04, 1 - 0.38 / height, "Prüfbericht Simulations-CSV", fontsize=17)
        figure.text(
            0.04,
            1 - 0.76 / height,
            f"Ordner  {shorten(str(directory), width=115)}",
        )
        figure.text(
            0.04,
            1 - 1.03 / height,
            f"Metadatenreferenz  {reference_name or 'keine geeignete CSV'}",
        )
        figure.text(
            0.04,
            1 - 1.35 / height,
            (
                f"{len(checks)} CSVs · {len(measured)} Kennfeldprüfungen · "
                f"{sum(item.complete for item in measured)} vollständig · "
                f"{sum(item.incomplete for item in measured)} unvollständig · "
                f"{sum(item.invalid for item in measured)} fehlerhaft"
            ),
        )

        rows: list[list[str]] = []
        for check in checks:
            counts = check.counts
            filename = (
                check.filename
                if len(check.filename) <= 68
                else f"{check.filename[:39]}…{check.filename[-28:]}"
            )
            rows.append(
                [
                    filename,
                    check.metadata_status,
                    str(counts.complete) if counts is not None else "—",
                    str(counts.incomplete) if counts is not None else "—",
                    str(counts.invalid) if counts is not None else "—",
                    (
                        "CSV-Fehler"
                        if "CSV-Fehler:" in check.detail
                        else "Nicht bewertet"
                        if counts is None
                        else ""
                    ),
                ]
            )

        if rows:
            table_height = 0.26 * (len(rows) + 1) / height
            axis = figure.add_axes(
                (0.04, 1 - 1.65 / height - table_height, 0.92, table_height)
            )
            axis.set_axis_off()
            table = axis.table(
                cellText=rows,
                colLabels=[
                    "CSV-Datei",
                    "Metadaten",
                    "Vollständig",
                    "Unvollständig",
                    "Fehlerhaft",
                    "Dateistatus",
                ],
                colWidths=[0.47, 0.16, 0.09, 0.10, 0.08, 0.10],
                cellLoc="left",
                colLoc="left",
                bbox=(0, 0, 1, 1),
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for (row, _), cell in table.get_celld().items():
                cell.set_edgecolor("#dddddd")
                cell.set_facecolor(
                    "#e6eef7" if row == 0 else "#f5f7fa" if row % 2 else "white"
                )
        else:
            figure.text(0.04, 1 - 1.8 / height, "Keine CSV-Dateien gefunden.")

        figure.text(
            0.04,
            0.35 / height,
            "—  Kennfeldzahl nicht ermittelt. Vollständige Dateinamen und Fehlerdetails im Log.",
            fontsize=8,
        )

        with NamedTemporaryFile(dir=directory, suffix=".pdf", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            figure.savefig(temporary, format="pdf")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)

    return output


def run_csv_audit(directory: Path, reference_csv: str | None = None) -> Path:
    directory = directory.resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ),
        key=lambda path: path.name.casefold(),
    )
    documents: dict[str, SimulationMetadata] = {}
    errors: dict[str, str] = {}

    for path in paths:
        try:
            documents[path.name] = read_metadata(path)
        except _DATA_ERRORS as exc:
            errors[path.name] = f"Metadatenfehler: {exc}"

    if reference_csv is not None:
        (reference_name,) = normalize_filenames(reference_csv)
        reference = documents.get(reference_name)
        if reference is None or not is_compatible_metadata(reference, reference):
            raise ValueError(
                f"CSV has no compatible reference metadata: {reference_name}"
            )
    else:
        reference_name, reference = next(
            (
                (name, document)
                for name, document in documents.items()
                if is_compatible_metadata(document, document)
            ),
            (None, None),
        )

    loader = DataLoader(directory)
    checks: list[CsvCheck] = []
    for path in paths:
        check = _check_file(
            path,
            documents.get(path.name),
            errors.get(path.name, ""),
            reference,
            loader,
        )
        checks.append(check)
        logger.info(
            "CSV audit: file=%s metadata=%s counts=%s detail=%s",
            check.filename,
            check.metadata_status,
            check.counts,
            check.detail,
        )

    output = _write_report(directory, reference_name, checks)
    logger.info("CSV audit report saved: %s", output)
    return output
