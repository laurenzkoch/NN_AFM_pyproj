from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.distributed.client.run_session import (
    NetworkRunSession,
)
from src.modules.simulation.distributed.client.worker_client import WorkerClient

RUN_ID = "a" * 32


class RecordingClient(WorkerClient):
    def __init__(self, url: str) -> None:
        super().__init__(url, "x" * 32)
        self.renewals: list[str] = []
        self.cancellations: list[str] = []

    def renew_run(self, run_id: str) -> float:
        self.renewals.append(run_id)
        return 300.0

    def cancel_run(
        self,
        run_id: str,
    ) -> dict[str, object]:
        self.cancellations.append(run_id)
        return {
            "run_id": run_id,
            "status": "cancelled",
            "restart_required": True,
        }


def test_session_acquires_and_closes_all_workers() -> None:
    first = RecordingClient("http://first")
    second = RecordingClient("http://second")
    cancellation = CancellationToken()

    with NetworkRunSession(
        [first, second],
        RUN_ID,
        on_failure=cancellation.request,
        is_cancelled=cancellation.is_requested,
        interval_seconds=60.0,
    ):
        assert first.renewals == [RUN_ID]
        assert second.renewals == [RUN_ID]

    assert first.cancellations == [RUN_ID]
    assert second.cancellations == [RUN_ID]
