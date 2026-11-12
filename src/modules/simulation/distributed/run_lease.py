"""Track one controller's right to keep a worker run active."""

import math
from collections.abc import Callable
from time import monotonic

from src.modules.simulation.distributed.contracts import parse_run_id


class RunLeaseError(RuntimeError):
    pass


class RunLeaseBusyError(RunLeaseError):
    pass


class RunLeaseExpiredError(RunLeaseError):
    pass


class RunLease:
    def __init__(
            self,
            timeout_seconds: float = 300.0,
            *,
            clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
                isinstance(timeout_seconds, bool)
                or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0
        ):
            raise ValueError(
                "timeout_seconds must be finite and positive."
            )

        self.timeout_seconds = timeout_seconds
        self._clock = clock
        self._run_id: str | None = None
        self._deadline: float | None = None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def renew(self, run_id: str) -> None:
        run_id = parse_run_id(run_id)
        now: float = self._clock()
        deadline: float | None = self._deadline

        if self._run_id is not None and self._run_id != run_id:
            raise RunLeaseBusyError(
                "The worker is owned by another run."
            )

        if deadline is not None and now >= deadline:
            raise RunLeaseExpiredError(
                "The controller lease has expired."
            )

        self._run_id = run_id
        self._deadline = now + self.timeout_seconds

    def expired_run_id(self) -> str | None:
        deadline: float | None = self._deadline

        if deadline is None:
            return None

        if self._clock() < deadline:
            return None

        return self._run_id

    def release(self, run_id: str) -> None:
        run_id = parse_run_id(run_id)

        if self._run_id is not None and self._run_id != run_id:
            raise RunLeaseBusyError(
                "Cannot release another run's lease."
            )

        self._run_id = None
        self._deadline = None
