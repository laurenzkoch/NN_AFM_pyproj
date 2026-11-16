import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_simulation_task,
)
from src.modules.simulation.distributed.server.task_store import (
    TaskConflictError,
    TaskStore,
)


def make_task() -> SimulationTask:
    return SimulationTask(
        protocol_version=2,
        task_id="run-id-test",
        run_id="a" * 32,
        kind="reference",
        setup_fingerprint="b" * 64,
        parameters={"ShaftSpeed": 1000.0},
    )


def test_run_id_survives_parsing() -> None:
    assert parse_simulation_task(make_task()) == make_task()


def test_version_two_requires_run_id() -> None:
    payload: dict[str, object] = dict(make_task())
    del payload["run_id"]

    with pytest.raises(ValueError, match="run ID"):
        parse_simulation_task(payload)


def test_database_migration_and_run_ownership(
    tmp_path: Path,
) -> None:
    path = tmp_path / "worker.sqlite3"

    legacy = make_task()
    legacy["protocol_version"] = 1
    legacy["task_id"] = "legacy-task"
    del legacy["run_id"]

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE tasks ("
            "task_id TEXT PRIMARY KEY, "
            "payload TEXT NOT NULL, "
            "status TEXT NOT NULL DEFAULT 'queued')"
        )
        connection.execute(
            "INSERT INTO tasks (task_id, payload) VALUES (?, ?)",
            (
                legacy["task_id"],
                json.dumps(legacy, sort_keys=True),
            ),
        )

    store = TaskStore(path)

    assert store.register(legacy) == (False, "queued")
    assert store.claim_next("b" * 64) == legacy
    store.finish(legacy["task_id"], status="rejected")

    task = make_task()
    assert store.register(task) == (True, "queued")
    assert store.register(task) == (False, "queued")

    reopened = TaskStore(path)

    saved = reopened.get(task["task_id"])
    assert saved is not None
    assert saved["run_id"] == "a" * 32

    old = reopened.get(legacy["task_id"])
    assert old is not None
    assert old["run_id"] is None

    task["run_id"] = "c" * 32

    with pytest.raises(TaskConflictError):
        reopened.register(task)
