"""Data structures for operating points and pending simulation tasks."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from src.modules.domain.reference_run import ReferenceRunResult


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    parameters: dict[str, float]
    reference: ReferenceRunResult
    base_speed_rpm: float
    dc_bus_voltage_v: float
    shaft_speed_norm: float
    log_context: str = ""

    def csv_reference_values(self) -> dict[str, float]:
        return {
            "ReferenceSpeedRPM": self.reference.reference_speed_rpm,
            "ReferenceKeFundamental": (
                self.reference.back_emf_constant_ll_peak_vs_per_rad
            ),
            "ReferencePeakBackEMFPhase": (
                self.reference.peak_back_emf_phase_v
            ),
            "BaseSpeedRPM": self.base_speed_rpm,
            "ShaftSpeedNorm": self.shaft_speed_norm,
        }


@dataclass
class PendingRequest:
    schema: tuple[str, ...]
    point: NDArray[np.float64]
    future: Future[tuple[list[float] | None, bool]]
    operating_point: OperatingPoint
    count: int = 1
    log_context: str = ""
    submitted_at: float = field(default_factory=perf_counter)