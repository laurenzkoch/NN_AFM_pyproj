"""Convert normalized operating coordinates into Motor-CAD inputs."""

from __future__ import annotations

import math
from collections.abc import Generator

import numpy as np
from numpy.typing import NDArray

from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.simulation_types import OperatingPoint


def generate_operating_points(
    geometry: dict[str, float],
    reference: ReferenceRunResult,
    dc_bus_voltage_v: float,
    operating_map: NDArray[np.float64],
    *,
    cancellation: CancellationToken,
    log_context: str = "",
) -> Generator[OperatingPoint]:
    base_speed_rpm: float = reference.calculate_base_speed_rpm(
        dc_bus_voltage_v
    )

    for speed_norm, q_density, d_density in operating_map:
        cancellation.raise_if_requested()

        shaft_speed_norm: float = float(speed_norm)
        q_current_density: float = float(q_density)
        d_current_density: float = float(d_density)

        shaft_speed_rpm: float = shaft_speed_norm * base_speed_rpm
        current_density: float = math.hypot(
            q_current_density,
            d_current_density,
        )
        phase_advance: float = math.degrees(
            math.atan2(-d_current_density, q_current_density)
        )

        if not all(
            math.isfinite(value)
            for value in (
                shaft_speed_rpm,
                current_density,
                phase_advance,
            )
        ):
            raise ValueError(
                "Operating-point conversion produced nonfinite values."
            )

        parameters: dict[str, float] = {
            **geometry,
            "DCBusVoltage": dc_bus_voltage_v,
            "ShaftSpeed": shaft_speed_rpm,
            "RMSCurrentDensity": current_density,
            "PhaseAdvance": phase_advance,
        }

        yield OperatingPoint(
            parameters=parameters,
            reference=reference,
            base_speed_rpm=base_speed_rpm,
            dc_bus_voltage_v=dc_bus_voltage_v,
            shaft_speed_norm=shaft_speed_norm,
            log_context=log_context,
        )