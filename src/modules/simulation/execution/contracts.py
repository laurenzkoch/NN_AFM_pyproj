"""Common executor interface without Motor-CAD dependencies."""

from concurrent.futures import Future
from typing import Protocol

from src.modules.domain.reference_run import ReferenceRunResult


class SimulationExecutor(Protocol):
    def submit_reference(
        self,
        parameters: dict[str, float],
        *,
        log_context: str = "",
    ) -> Future[ReferenceRunResult | None]: ...

    def submit_load(
        self,
        parameters: dict[str, float],
        *,
        log_context: str = "",
    ) -> Future[tuple[list[float] | None, bool]]: ...

    def shutdown(self, *, wait: bool = True) -> None: ...

    def abort(self) -> None: ...
