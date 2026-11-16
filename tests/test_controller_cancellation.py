import pytest

from src.modules.simulation.distributed.client.worker_client import (
    WorkerClient,
    WorkerClientError,
    WorkerConnectionError,
)
from src.modules.simulation.distributed.client.worker_pool import WorkerPool

RUN_ID = "a" * 32
FINGERPRINT = "b" * 64


class RecordingClient(WorkerClient):
    def __init__(
        self,
        url: str,
        *,
        unavailable: bool = False,
    ) -> None:
        super().__init__(url, "x" * 32)
        self.unavailable = unavailable
        self.cancelled_runs: list[str] = []

    def health(
        self,
        expected_fingerprint: str,
    ) -> dict[str, object]:
        return {
            "execution_enabled": True,
            "max_workers": 1,
            "available_workers": 1,
        }

    def cancel_run(
        self,
        run_id: str,
    ) -> dict[str, object]:
        self.cancelled_runs.append(run_id)

        if self.unavailable:
            raise WorkerConnectionError("worker offline")

        return {
            "run_id": run_id,
            "status": "cancelled",
            "restart_required": True,
        }


@pytest.mark.parametrize("unavailable", [False, True])
def test_abort_notifies_every_worker(
    unavailable: bool,
) -> None:
    first = RecordingClient(
        "http://first",
        unavailable=unavailable,
    )
    second = RecordingClient("http://second")
    pool = WorkerPool([first, second], FINGERPRINT)

    try:
        if unavailable:
            with pytest.raises(
                WorkerClientError,
                match="not confirmed",
            ):
                pool.abort_run(RUN_ID)
        else:
            pool.abort_run(RUN_ID)

        assert first.cancelled_runs == [RUN_ID]
        assert second.cancelled_runs == [RUN_ID]

    finally:
        pool.shutdown(
            wait=True,
            cancel_futures=True,
        )
