"""Distribute simulation tasks over configured HTTP workers."""

import logging
import math
from concurrent.futures import (
    CancelledError,
    Future,
    ThreadPoolExecutor,
)
from queue import Queue
from threading import Event, Lock

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_run_id,
    parse_simulation_task,
)
from src.modules.simulation.distributed.worker_client import (
    WorkerClient,
    WorkerClientError,
    WorkerConnectionError,
)

logger = logging.getLogger(__name__)


class WorkerPool:
    def __init__(
            self,
            clients: list[WorkerClient],
            setup_fingerprint: str,
            poll_interval: float = 1.0,
    ) -> None:
        if not clients:
            raise ValueError("Configure at least one worker.")

        if (
                not math.isfinite(poll_interval)
                or poll_interval <= 0
        ):
            raise ValueError(
                "poll_interval must be finite and positive."
            )

        self._clients = tuple(clients)
        self.setup_fingerprint = setup_fingerprint
        self.poll_interval = poll_interval
        self._stop = Event()
        self._lock = Lock()
        self._closed = False
        self._slots: Queue[WorkerClient] = Queue()

        self._tasks: dict[
            str,
            tuple[SimulationTask, Future[dict[str, object]]],
        ] = {}

        self.capacity = 0

        for client in clients:
            health = client.health(setup_fingerprint)

            if health.get("execution_enabled") is not True:
                raise WorkerClientError(
                    "A configured worker has execution disabled."
                )

            count = health.get("max_workers")

            if type(count) is not int or count < 1:
                raise WorkerClientError(
                    "A worker reported an invalid capacity."
                )

            for _ in range(count):
                self._slots.put(client)

            self.capacity += count

        self._threads = ThreadPoolExecutor(
            max_workers=self.capacity,
            thread_name_prefix="simulation-http",
        )

    def submit(
            self,
            payload: SimulationTask,
    ) -> Future[dict[str, object]]:
        task = parse_simulation_task(payload)

        if task["setup_fingerprint"] != self.setup_fingerprint:
            raise ValueError(
                "The task has a different simulation setup."
            )

        with self._lock:
            if self._closed:
                raise RuntimeError("The worker pool is closed.")

            existing = self._tasks.get(task["task_id"])

            if existing is not None:
                if existing[0] != task:
                    raise ValueError(
                        "Task ID already has different parameters."
                    )

                return existing[1]

            future = self._threads.submit(self._execute, task)
            self._tasks[task["task_id"]] = (task, future)

            return future

    def _execute(
            self,
            task: SimulationTask,
    ) -> dict[str, object]:
        client = self._slots.get()
        sent = False
        attempted = False
        disconnected = False

        try:
            while not self._stop.is_set():
                try:
                    if not sent:
                        if not attempted:
                            health = client.health(
                                self.setup_fingerprint
                            )

                            if (
                                    health.get("execution_enabled")
                                    is not True
                            ):
                                raise WorkerClientError(
                                    "Worker dispatch is paused: "
                                    f"{health.get('last_error')}"
                                )

                            available = health.get(
                                "available_workers"
                            )

                            if (
                                    type(available) is not int
                                    or available < 0
                            ):
                                raise WorkerClientError(
                                    "Invalid available worker count."
                                )

                            if available == 0:
                                self._slots.put(client)
                                client = self._slots.get()
                                self._stop.wait(self.poll_interval)
                                continue

                        attempted = True
                        client.submit(task)
                        sent = True

                        logger.info(
                            "Network task submitted: task_id=%s worker=%s",
                            task["task_id"],
                            client.base_url,
                        )

                    result = client.get_task(task["task_id"])

                except WorkerConnectionError as error:
                    if not disconnected:
                        logger.warning(
                            "Worker connection interrupted: "
                            "task_id=%s detail=%s",
                            task["task_id"],
                            error,
                        )
                        disconnected = True

                    if not attempted:
                        self._slots.put(client)
                        client = self._slots.get()

                    self._stop.wait(self.poll_interval)
                    continue

                if disconnected:
                    logger.info(
                        "Worker connection restored: task_id=%s",
                        task["task_id"],
                    )
                    disconnected = False

                status = result["status"]

                if status in ("completed", "rejected"):
                    logger.info(
                        "Network task finished: task_id=%s worker=%s status=%s",
                        task["task_id"],
                        client.base_url,
                        status,
                    )
                    return result

                if status == "cancelled":
                    raise CancelledError(
                        "Remote task was cancelled: "
                        f"{task['task_id']}"
                    )

                if status == "failed":
                    raise WorkerClientError(
                        f"Task {task['task_id']} failed: "
                        f"{result.get('error')}"
                    )

                self._stop.wait(self.poll_interval)

            raise CancelledError(
                "Stopped tracking remote task; "
                "accepted tasks may still finish."
            )

        finally:
            self._slots.put(client)

    def release_completed(self, task_id: str) -> None:
        with self._lock:
            existing = self._tasks.get(task_id)

            if existing is None:
                return

            if not existing[1].done():
                raise RuntimeError(
                    "Cannot release an unfinished task."
                )

            del self._tasks[task_id]

    def abort_run(self, run_id: str) -> None:
        run_id = parse_run_id(run_id)

        with self._lock:
            self._closed = True
            self._stop.set()

        failures: list[str] = []

        try:
            for client in self._clients:
                try:
                    client.cancel_run(run_id)

                except Exception as error:
                    failures.append(
                        f"{client.base_url}: {error}"
                    )
                    logger.exception(
                        "Worker cancellation failed: "
                        "run_id=%s worker=%s",
                        run_id,
                        client.base_url,
                    )

                else:
                    logger.info(
                        "Worker cancellation confirmed: "
                        "run_id=%s worker=%s",
                        run_id,
                        client.base_url,
                    )

        finally:
            self._threads.shutdown(
                wait=True,
                cancel_futures=True,
            )

            with self._lock:
                self._tasks.clear()

        if failures:
            raise WorkerClientError(
                "Run cancellation was not confirmed "
                "by every worker: "
                + "; ".join(failures)
            )

    def shutdown(
            self,
            *,
            wait: bool = True,
            cancel_futures: bool = False,
    ) -> None:
        with self._lock:
            self._closed = True
            self._stop.set()

        self._threads.shutdown(
            wait=wait,
            cancel_futures=cancel_futures,
        )
