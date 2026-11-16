from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.modules.simulation.distributed.contracts import SimulationTask
from src.modules.simulation.distributed.server.run_lease import RunLease
from src.modules.simulation.distributed.server.task_store import (
    TaskConflictError,
    TaskStore,
)
from src.modules.simulation.distributed.server.worker_runtime import WorkerRuntime

RUN_ID = "a" * 32
FINGERPRINT = "b" * 64


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def test_expiry_stops_worker_and_cancels_queued_task(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    store = TaskStore(tmp_path / "worker.sqlite3")
    stops: list[bool] = []

    task = SimulationTask(
        protocol_version=2,
        task_id="watchdog-task",
        run_id=RUN_ID,
        kind="reference",
        setup_fingerprint=FINGERPRINT,
        parameters={"ShaftSpeed": 1000.0},
    )

    with ThreadPoolExecutor(max_workers=1) as executor:

        def stop_processes() -> None:
            stops.append(True)

        runtime = WorkerRuntime(
            task_store=store,
            executor=executor,
            setup_fingerprint=FINGERPRINT,
            max_workers=1,
            stop_processes=stop_processes,
            lease=RunLease(10.0, clock=clock),
        )

        with pytest.raises(
            TaskConflictError,
            match="heartbeat",
        ):
            runtime.register_task(task)

        runtime.renew_run(RUN_ID)
        runtime.register_task(task)

        clock.seconds = 10.0
        runtime.tick()
        runtime.tick()

        assert stops == [True]

        saved = store.get(task["task_id"])
        assert saved is not None
        assert saved["status"] == "cancelled"

        assert runtime.status()["execution_enabled"] is False
        assert runtime.status()["restart_required"] is True

        with pytest.raises(
            TaskConflictError,
            match="paused",
        ):
            runtime.renew_run(RUN_ID)
