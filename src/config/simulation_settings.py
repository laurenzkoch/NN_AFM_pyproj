"""User-editable settings for starting simulations."""

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class SimulationTimeouts:
    reference_seconds: float = 900.0
    load_seconds: float = 600.0

    def __post_init__(self) -> None:
        for name, value in (
            ("reference_seconds", self.reference_seconds),
            ("load_seconds", self.load_seconds),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")


DEFAULT_SIMULATION_TIMEOUTS = SimulationTimeouts()


@dataclass(frozen=True, slots=True)
class SimulationSettings:
    design_combinations: tuple[tuple[int, int], ...] = ((1, 1),)
    worker_urls: tuple[str, ...] = ()
    local_workers: int = 4
    generator_type: Literal["v2"] = "v2"
    start_eduvpn: bool = False
    heartbeat_interval_seconds: float = 10.0
    timeouts: SimulationTimeouts = DEFAULT_SIMULATION_TIMEOUTS
    csv_paths: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.local_workers) is not int or self.local_workers < 1:
            raise ValueError("local_workers must be a positive integer.")

        if (
            isinstance(self.heartbeat_interval_seconds, bool)
            or not math.isfinite(self.heartbeat_interval_seconds)
            or self.heartbeat_interval_seconds <= 0
        ):
            raise ValueError("heartbeat_interval_seconds must be finite and positive.")

        if self.generator_type != "v2":
            raise ValueError("Only generator type v2 is supported.")
