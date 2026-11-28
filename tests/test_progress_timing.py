import pytest

from src.modules.runtime.events import EventType
from src.modules.runtime.pipeline import MyPipeline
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


def test_remaining_time_refresh_is_limited_to_one_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()

    monkeypatch.setattr(
        "src.modules.runtime.pipeline.perf_counter",
        clock,
    )

    pipeline = MyPipeline(
        service_name="ETA test",
        num_kernel=1,
    )

    timing = ProgressTiming(
        100,
        clock=clock,
    )

    try:
        clock.seconds = 10.0
        timing.advance(10)

        first = pipeline._get_remaining_time_text(timing)

        assert first == format_duration(90.0)

        clock.seconds = 10.5
        timing.advance(10)

        assert pipeline._get_remaining_time_text(timing) == first

        clock.seconds = 11.0

        assert pipeline._get_remaining_time_text(timing) == format_duration(41.5)

        clock.seconds = 12.0
        assert pipeline._get_remaining_time_text(timing) == format_duration(40.5)

        pipeline._terminal_event = EventType.FINISHED

        assert pipeline._get_remaining_time_text(timing) == "00:00:00"

    finally:
        pipeline._close_queues()
