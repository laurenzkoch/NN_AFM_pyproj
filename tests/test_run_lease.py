import pytest

from src.modules.simulation.distributed.server.run_lease import (
    RunLease,
    RunLeaseBusyError,
    RunLeaseExpiredError,
)

RUN_ID = "a" * 32


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def test_lease_expires_at_deadline() -> None:
    clock = FakeClock()
    lease = RunLease(300.0, clock=clock)

    assert lease.expired_run_id() is None

    lease.renew(RUN_ID)

    clock.seconds = 299.0
    assert lease.expired_run_id() is None

    clock.seconds = 300.0
    assert lease.expired_run_id() == RUN_ID


def test_heartbeat_extends_deadline() -> None:
    clock = FakeClock()
    lease = RunLease(300.0, clock=clock)

    lease.renew(RUN_ID)

    clock.seconds = 200.0
    lease.renew(RUN_ID)

    clock.seconds = 300.0
    assert lease.expired_run_id() is None

    clock.seconds = 500.0
    assert lease.expired_run_id() == RUN_ID


def test_expired_lease_cannot_be_revived() -> None:
    clock = FakeClock()
    lease = RunLease(300.0, clock=clock)

    lease.renew(RUN_ID)
    clock.seconds = 300.0

    with pytest.raises(RunLeaseExpiredError):
        lease.renew(RUN_ID)


def test_another_run_cannot_renew_or_release() -> None:
    lease = RunLease()
    lease.renew(RUN_ID)

    with pytest.raises(RunLeaseBusyError):
        lease.renew("b" * 32)

    with pytest.raises(RunLeaseBusyError):
        lease.release("b" * 32)

    assert lease.run_id == RUN_ID


def test_release_clears_lease() -> None:
    clock = FakeClock()
    lease = RunLease(300.0, clock=clock)

    lease.renew(RUN_ID)
    lease.release(RUN_ID)

    clock.seconds = 1000.0

    assert lease.run_id is None
    assert lease.expired_run_id() is None


@pytest.mark.parametrize(
    "timeout",
    [0.0, -1.0, float("inf"), float("nan"), True],
)
def test_invalid_timeout_is_rejected(timeout: float) -> None:
    with pytest.raises(ValueError):
        RunLease(timeout)
