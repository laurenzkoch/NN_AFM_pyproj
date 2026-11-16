from pathlib import Path

import pytest

from src.modules.simulation.distributed.contracts import SimulationTask
from src.modules.simulation.distributed.server.task_store import (
    TaskConflictError,
    TaskStore,
)

RUN_ID = "a" * 32
FINGERPRINT = "b" * 64


def make_task(task_id: str) -> SimulationTask:
    return SimulationTask(
        protocol_version=2,
        task_id=task_id,
        run_id=RUN_ID,
        kind="reference",
        setup_fingerprint=FINGERPRINT,
        parameters={"ShaftSpeed": 1000.0},
    )


def test_cancelled_run_stays_closed_after_restart(
    tmp_path: Path,
) -> None:
    path = tmp_path / "worker.sqlite3"
    store = TaskStore(path)

    store.register(make_task("running"))
    store.register(make_task("queued"))
    store.claim_next(FINGERPRINT)

    assert store.cancel_run(RUN_ID) == 2
    assert store.cancel_run(RUN_ID) == 0

    reopened = TaskStore(path)
    assert reopened.claim_next(FINGERPRINT) is None

    for task_id in ("running", "queued"):
        saved = reopened.get(task_id)
        assert saved is not None
        assert saved["status"] == "cancelled"
        assert saved["result"] is None

    with pytest.raises(TaskConflictError, match="cancelled"):
        reopened.register(make_task("late"))


def test_another_active_run_is_protected(
    tmp_path: Path,
) -> None:
    store = TaskStore(tmp_path / "worker.sqlite3")
    store.register(make_task("active"))

    other = make_task("other")
    other["run_id"] = "c" * 32

    with pytest.raises(TaskConflictError, match="another run"):
        store.register(other)

    with pytest.raises(TaskConflictError, match="another run"):
        store.cancel_run("c" * 32)

    assert store.claim_next(FINGERPRINT) == make_task("active")
