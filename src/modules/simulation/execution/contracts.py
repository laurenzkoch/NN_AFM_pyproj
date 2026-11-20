"""Common executor interface without Motor-CAD dependencies."""

from collections.abc import Callable
from concurrent.futures import Future
from typing import Protocol

from src.modules.domain.reference_run import ReferenceRunResult


class AcknowledgedResultFuture[ResultT](Future[ResultT]):
    """A remote result that can be acknowledged once consumed."""

    def __init__(self) -> None:
        super().__init__()
        self._acknowledgement: Callable[[], None] | None = None

    def set_acknowledgement(self, callback: Callable[[], None]) -> None:
        self._acknowledgement = callback

    def acknowledge_consumed_result(self) -> None:
        callback = self._acknowledgement
        if callback is not None:
            self._acknowledgement = None
            callback()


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
