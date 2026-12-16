"""Find completed operating points in the existing result CSV."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.config.config_mcad_parameters import CSV_PARAMETERS
from src.modules.data_management.csv_io import iter_result_csv_rows
from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.geometry.parameter_schema import GEOMETRY_INPUT_COLUMNS
from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.simulation_types import OperatingPoint

_GEOMETRY_COLUMNS = (*GEOMETRY_INPUT_COLUMNS, "AFM_D_Rotor", "Motor_Length")
_MACHINE_COLUMNS = (*_GEOMETRY_COLUMNS, "DCBusVoltage")
_REFERENCE_COLUMNS = (
    "ReferenceSpeedRPM",
    "ReferenceKeFundamental",
    "ReferencePeakBackEMFPhase",
    "BaseSpeedRPM",
)
_POINT_COLUMNS = (
    "ShaftSpeedNorm",
    "ShaftSpeed",
    "RMSCurrentDensity",
    "PhaseAdvance",
)
_RTOL = 1e-10
_ATOL = 1e-9


@dataclass(frozen=True, slots=True)
class SavedMap:
    reference: ReferenceRunResult
    coordinates: NDArray[np.float64]

    def existing_indices(self, points: Iterable[OperatingPoint]) -> set[int]:
        existing: set[int] = set()

        for index, point in enumerate(points):
            expected = (
                point.shaft_speed_norm,
                point.parameters["ShaftSpeed"],
                point.parameters["RMSCurrentDensity"],
                point.parameters["PhaseAdvance"],
            )
            matches = np.isclose(
                self.coordinates, expected, rtol=_RTOL, atol=_ATOL
            ).all(axis=1)
            if bool(matches.any()):
                existing.add(index)

        return existing


class ResumeIndex:
    def __init__(self) -> None:
        self._rows: dict[tuple[float, ...], list[tuple[float, ...]]] = {}

    @classmethod
    def from_csv(cls, path: Path, cancellation: CancellationToken) -> ResumeIndex:
        index = cls()
        if not path.is_file():
            return index

        machine_positions = tuple(
            CSV_PARAMETERS.index(name) for name in _MACHINE_COLUMNS
        )
        row_positions = tuple(
            CSV_PARAMETERS.index(name)
            for name in (*_REFERENCE_COLUMNS, *_POINT_COLUMNS)
        )

        for row in iter_result_csv_rows(
            path,
            check_cancelled=cancellation.raise_if_requested,
        ):
            key = tuple(row[position] for position in machine_positions)
            values = tuple(row[position] for position in row_positions)
            index._rows.setdefault(key, []).append(values)

        return index

    def find(
        self,
        geometry: dict[str, float],
        dc_bus_voltage_v: float,
    ) -> SavedMap | None:
        if set(geometry) != set(_GEOMETRY_COLUMNS):
            return None

        expected_key = (
            *(geometry[name] for name in _GEOMETRY_COLUMNS),
            dc_bus_voltage_v,
        )
        candidates = [
            rows
            for key, rows in self._rows.items()
            if np.allclose(key, expected_key, rtol=_RTOL, atol=_ATOL)
        ]
        if len(candidates) != 1:
            return None

        values = np.asarray(candidates[0], dtype=np.float64)
        references = values[:, : len(_REFERENCE_COLUMNS)]
        stored = references[0]
        if not np.allclose(references, stored, rtol=_RTOL, atol=_ATOL):
            return None

        try:
            reference = ReferenceRunResult(
                reference_speed_rpm=float(stored[0]),
                back_emf_constant_ll_peak_vs_per_rad=float(stored[1]),
                peak_back_emf_phase_v=float(stored[2]),
            )
        except ValueError:
            return None

        if not np.isclose(
            stored[3],
            reference.calculate_base_speed_rpm(dc_bus_voltage_v),
            rtol=_RTOL,
            atol=_ATOL,
        ):
            return None

        return SavedMap(reference, values[:, len(_REFERENCE_COLUMNS) :])
