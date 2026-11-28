"""Estimate remaining work from the current run's measured progress."""

import math
from collections.abc import Callable
from time import monotonic


class ProgressTiming:
    def __init__(
        self,
        total_units: int,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(total_units) is not int or total_units < 1:
            raise ValueError("total_units must be a positive integer.")

        self.total_units = total_units
        self.completed_units = 0
        self.measured_units = 0

        self._clock = clock
        self._started_at = clock()
        self._stopped_at: float | None = None
        self._estimated_finish_at: float | None = None

    def advance(
        self,
        increment: int,
        *,
        credited: bool = False,
    ) -> None:
        if type(increment) is not int or increment < 0:
            raise ValueError("increment must be a non-negative integer.")

        if self.completed_units + increment > self.total_units:
            raise ValueError("Progress exceeds the configured total.")

        if increment == 0:
            return

        self.completed_units += increment

        if not credited:
            self.measured_units += increment

        if self.measured_units:
            now = self._clock()
            elapsed = max(0.0, now - self._started_at)
            remaining_units = self.total_units - self.completed_units
            self._estimated_finish_at = (
                now + elapsed * remaining_units / self.measured_units
            )

    @property
    def elapsed_seconds(self) -> float:
        now = self._clock() if self._stopped_at is None else self._stopped_at
        return max(0.0, now - self._started_at)

    @property
    def remaining_seconds(self) -> float | None:
        if self.completed_units == self.total_units:
            return 0.0

        if self._estimated_finish_at is None:
            return None

        now = self._clock() if self._stopped_at is None else self._stopped_at
        return max(0.0, self._estimated_finish_at - now)

    def stop(self) -> None:
        if self._stopped_at is None:
            self._stopped_at = self._clock()


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"

    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Duration must be finite and non-negative.")

    whole_seconds = math.ceil(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
