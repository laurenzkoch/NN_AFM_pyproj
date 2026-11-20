"""Persist distributed tasks and their execution state."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_run_id,
    parse_simulation_task,
)


class TaskConflictError(ValueError):
    pass


class TaskStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        with self._connection() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS tasks ("
                "task_id TEXT PRIMARY KEY, payload TEXT NOT NULL, "
                "status TEXT NOT NULL DEFAULT 'queued', "
                "result TEXT, error TEXT)"
            )

            columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}

            if "result" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN result TEXT")
            if "error" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN error TEXT")
            if "run_id" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN run_id TEXT")
            if "acknowledged" not in columns:
                connection.execute(
                    "ALTER TABLE tasks ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0"
                )

            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_run_status "
                "ON tasks (run_id, status)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cancelled_runs (run_id TEXT PRIMARY KEY)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS finished_runs (run_id TEXT PRIMARY KEY)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_pending_run "
                "ON tasks (run_id) "
                "WHERE status IN ('queued', 'running')"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with (
            closing(sqlite3.connect(self.database_path, timeout=10)) as connection,
            connection,
        ):
            yield connection

    def register(self, task: SimulationTask) -> tuple[bool, str]:
        task = parse_simulation_task(task)
        payload = json.dumps(task, sort_keys=True, allow_nan=False)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")

            existing = connection.execute(
                "SELECT payload, status FROM tasks WHERE task_id = ?",
                (task["task_id"],),
            ).fetchone()

            if existing is not None:
                if existing[0] != payload:
                    raise TaskConflictError("Task ID already has different parameters.")
                return False, str(existing[1])

            run_id = task.get("run_id")

            if (
                run_id is not None
                and connection.execute(
                    "SELECT 1 FROM cancelled_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The simulation run has been cancelled.")

            if (
                connection.execute(
                    "SELECT 1 FROM tasks "
                    "WHERE status IN ('queued', 'running') "
                    "AND run_id IS NOT ? LIMIT 1",
                    (run_id,),
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The worker is busy with another run.")

            connection.execute(
                "INSERT INTO tasks (task_id, payload, run_id) VALUES (?, ?, ?)",
                (
                    task["task_id"],
                    payload,
                    task.get("run_id"),
                ),
            )

        return True, "queued"

    def get(self, task_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT status, result, error, run_id, acknowledged "
                "FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()

        if row is None:
            return None

        return {
            "task_id": task_id,
            "run_id": row[3],
            "status": str(row[0]),
            "result": None if row[1] is None else json.loads(row[1]),
            "error": row[2],
            "acknowledged": bool(row[4]),
        }

    def acknowledge_result(self, run_id: str, task_id: str) -> bool:
        run_id = parse_run_id(run_id)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status, acknowledged FROM tasks "
                "WHERE run_id = ? AND task_id = ?",
                (run_id, task_id),
            ).fetchone()

            if row is None:
                return False

            if row[0] != "completed":
                raise TaskConflictError("Only completed results can be acknowledged.")

            if not row[1]:
                connection.execute(
                    "UPDATE tasks SET result = NULL, acknowledged = 1 "
                    "WHERE run_id = ? AND task_id = ?",
                    (run_id, task_id),
                )

            return True

    def ensure_run_available(self, run_id: str) -> None:
        run_id = parse_run_id(run_id)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if (
                connection.execute(
                    "SELECT 1 FROM finished_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The simulation run has already finished.")

            if (
                connection.execute(
                    "SELECT 1 FROM cancelled_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The simulation run has been cancelled.")

            if (
                connection.execute(
                    "SELECT 1 FROM tasks "
                    "WHERE status IN ('queued', 'running') "
                    "AND run_id IS NOT ? LIMIT 1",
                    (run_id,),
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The worker is busy with another run.")

    def is_run_finished(self, run_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM finished_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return row is not None

    def ensure_run_drained(self, run_id: str) -> None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM tasks WHERE run_id = ? "
                "AND status IN ('queued', 'running') LIMIT 1",
                (run_id,),
            ).fetchone()
            if row is not None:
                raise TaskConflictError("The simulation run still has pending tasks.")

    def mark_run_finished(self, run_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO finished_runs (run_id) VALUES (?)", (run_id,)
            )

    def cancel_run(self, run_id: str) -> int:
        run_id = parse_run_id(run_id)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if (
                connection.execute(
                    "SELECT 1 FROM tasks "
                    "WHERE status IN ('queued', 'running') "
                    "AND run_id IS NOT ? LIMIT 1",
                    (run_id,),
                ).fetchone()
                is not None
            ):
                raise TaskConflictError("The worker is busy with another run.")

            connection.execute(
                "INSERT OR IGNORE INTO cancelled_runs (run_id) VALUES (?)",
                (run_id,),
            )

            cursor = connection.execute(
                "UPDATE tasks "
                "SET status = 'cancelled', result = NULL, error = ? "
                "WHERE run_id = ? "
                "AND status IN ('queued', 'running')",
                (
                    "Simulation cancelled by controller.",
                    run_id,
                ),
            )

            return cursor.rowcount

    def mark_interrupted_tasks(self) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE tasks SET status = 'failed', "
                "result = NULL, error = ? "
                "WHERE status IN ('queued', 'running')",
                ("Previous worker server stopped before completing the task.",),
            )

            return cursor.rowcount

    def claim_next(
        self,
        setup_fingerprint: str,
        *,
        run_id: str | None = None,
    ) -> SimulationTask | None:
        if run_id is None:
            query = (
                "SELECT task_id, payload FROM tasks "
                "WHERE status = 'queued' ORDER BY rowid LIMIT 1"
            )
            parameters: tuple[str, ...] = ()
        else:
            query = (
                "SELECT task_id, payload FROM tasks "
                "WHERE status = 'queued' AND run_id = ? ORDER BY rowid LIMIT 1"
            )
            parameters = (run_id,)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")

            while True:
                row = connection.execute(query, parameters).fetchone()

                if row is None:
                    return None

                try:
                    task = parse_simulation_task(json.loads(row[1]))

                    if task["task_id"] != row[0]:
                        raise ValueError("Stored task identity differs.")

                    if task["setup_fingerprint"] != setup_fingerprint:
                        raise ValueError("Stored task has a different setup.")

                except (TypeError, ValueError) as error:
                    connection.execute(
                        "UPDATE tasks SET status = 'failed', error = ? "
                        "WHERE task_id = ?",
                        (str(error), row[0]),
                    )
                    continue

                connection.execute(
                    "UPDATE tasks SET status = 'running' WHERE task_id = ?",
                    (task["task_id"],),
                )

                return task

    def finish(
        self,
        task_id: str,
        *,
        status: Literal["completed", "rejected", "failed"],
        result: object = None,
        error: str | None = None,
    ) -> None:
        if status not in ("completed", "rejected", "failed"):
            raise ValueError("Invalid terminal task status.")

        payload = None if result is None else json.dumps(result, allow_nan=False)

        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE tasks SET status = ?, result = ?, error = ? "
                "WHERE task_id = ? AND status = 'running'",
                (status, payload, error, task_id),
            )

            if cursor.rowcount != 1:
                raise ValueError("The task does not exist or is not running.")
