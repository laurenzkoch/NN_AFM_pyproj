import pytest

from src.modules.runtime.progress_timing import (
    ProgressTiming,
    format_duration,
)


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def test_new_progress_estimates_remaining_time() -> None:
    clock = FakeClock()
    timing = ProgressTiming(100, clock=clock)

    clock.seconds = 10.0
    timing.advance(10)

    assert timing.remaining_seconds == 90.0


def test_restored_work_does_not_inflate_speed() -> None:
    clock = FakeClock()
    timing = ProgressTiming(100, clock=clock)

    timing.advance(80, credited=True)
    assert timing.remaining_seconds is None

    clock.seconds = 10.0
    timing.advance(5)

    assert timing.remaining_seconds == 30.0


def test_all_cached_work_has_zero_remaining_time() -> None:
    timing = ProgressTiming(100)
    timing.advance(100, credited=True)

    assert timing.remaining_seconds == 0.0


def test_stopping_freezes_elapsed_time() -> None:
    clock = FakeClock()
    timing = ProgressTiming(100, clock=clock)

    clock.seconds = 10.0
    timing.stop()

    clock.seconds = 100.0
    assert timing.elapsed_seconds == 10.0


def test_duration_format() -> None:
    assert format_duration(None) == "—"
    assert format_duration(3661.2) == "01:01:02"


def test_progress_must_not_exceed_total() -> None:
    timing = ProgressTiming(1)

    with pytest.raises(ValueError, match="exceeds"):
        timing.advance(2)
