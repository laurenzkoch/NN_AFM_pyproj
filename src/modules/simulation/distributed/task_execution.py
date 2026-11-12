"""Execute validated tasks inside an initialized Motor-CAD process."""

import logging
from dataclasses import asdict
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from typing import Literal, TypedDict

from src.modules.data_managment.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.process.motor_cad_processes.mcad_instance_handling import (
    init_mcad_instance,
)
from src.modules.simulation.execution import workers
from src.modules.simulation.distributed.contracts import (
    parse_simulation_task,
)

_worker_fingerprint: str | None = None


class TaskExecutionResult(TypedDict):
    task_id: str
    outcome: Literal["completed", "rejected"]
    result: dict[str, float] | list[float] | None


def initialize_task_worker(
        log_queue: ProcessQueue[logging.LogRecord],
        temp_root: Path,
        expected_fingerprint: str,
) -> None:
    global _worker_fingerprint

    _worker_fingerprint = None
    actual = build_simulation_metadata()["fingerprint"]

    if actual != expected_fingerprint:
        raise ValueError(
            "The Motor-CAD process has a different simulation setup."
        )

    init_mcad_instance(log_queue, temp_root)
    _worker_fingerprint = actual


def execute_simulation_task(payload: object) -> TaskExecutionResult:
    task = parse_simulation_task(payload)

    if _worker_fingerprint is None:
        raise RuntimeError(
            "The simulation process has not been initialized."
        )

    if task["setup_fingerprint"] != _worker_fingerprint:
        raise ValueError("The task has a different simulation setup.")

    context = f"network_task={task['task_id']}"

    if task["kind"] == "reference":
        reference = workers.execute_reference_simulation(
            task["parameters"],
            log_context=context,
        )

        return TaskExecutionResult(
            task_id=task["task_id"],
            outcome="rejected" if reference is None else "completed",
            result=None if reference is None else asdict(reference),
        )

    values, succeeded = workers.execute_simulation(
        task["parameters"],
        log_context=context,
    )

    return TaskExecutionResult(
        task_id=task["task_id"],
        outcome="completed" if succeeded else "rejected",
        result=values if succeeded else None,
    )
