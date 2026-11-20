"""Dispatch queued tasks and persist completed process results."""

import logging
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from threading import RLock

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_run_id,
    parse_simulation_task,
)
from src.modules.simulation.distributed.server.run_lease import RunLease
from src.modules.simulation.distributed.server.task_execution import (
    TaskExecutionResult,
    execute_simulation_task,
)
from src.modules.simulation.distributed.server.task_store import (
    TaskConflictError,
    TaskStore,
)

logger = logging.getLogger(__name__)


class WorkerRuntime:
    def __init__(
        self,
        *,
        task_store: TaskStore,
        executor: Executor,
        setup_fingerprint: str,
        max_workers: int,
        stop_processes: Callable[[], None] | None = None,
        lease: RunLease | None = None,
        executor_factory: Callable[[], ProcessPoolExecutor] | None = None,
    ) -> None:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer.")

        self.task_store = task_store
        self.executor = executor
        self.setup_fingerprint = setup_fingerprint
        self.max_workers = max_workers
        self._stop_processes = stop_processes
        self._executor_factory = executor_factory
        self._control_lock = RLock()
        self._processes_stopped = False
        self._lease = lease
        self._lease_expiry_handled = False

        self.last_error: str | None = None
        self._accept_jobs = True
        self._running: dict[Future[TaskExecutionResult], str] = {}

    def status(self) -> dict[str, object]:
        enabled = self._accept_jobs and self.last_error is None
        busy = len(self._running)

        return {
            "execution_enabled": enabled,
            "max_workers": self.max_workers,
            "busy_workers": busy,
            "available_workers": (max(0, self.max_workers - busy) if enabled else 0),
            "last_error": self.last_error,
            "restart_required": self._processes_stopped,
            "controller_lease_required": self._lease is not None,
            "active_run_id": (None if self._lease is None else self._lease.run_id),
            "controller_timeout_seconds": (
                None if self._lease is None else self._lease.timeout_seconds
            ),
        }

    def tick(self) -> None:
        with self._control_lock:
            self._tick()

    def _tick(self) -> None:
        if self._lease is not None and not self._lease_expiry_handled:
            expired_run = self._lease.expired_run_id()

            if expired_run is not None:
                self._lease_expiry_handled = True

                logger.warning(
                    "Controller heartbeat expired: run_id=%s",
                    expired_run,
                )

                try:
                    self.cancel_run(expired_run)

                except Exception as error:
                    self._accept_jobs = False
                    self.last_error = f"Watchdog termination failed: {error}"
                    logger.exception(
                        "Watchdog termination failed: run_id=%s",
                        expired_run,
                    )

                return

        self.collect_finished()

        if not self._accept_jobs or self.last_error is not None:
            return

        lease = self._lease
        run_id = None if lease is None else lease.run_id

        if lease is not None and run_id is None:
            return

        while len(self._running) < self.max_workers:
            task = self.task_store.claim_next(
                self.setup_fingerprint,
                run_id=run_id,
            )

            if task is None:
                break

            task_id = task["task_id"]

            try:
                if run_id is not None and task.get("run_id") != run_id:
                    raise ValueError("Queued task has no matching controller lease.")

                future = self.executor.submit(
                    execute_simulation_task,
                    task,
                )
            except Exception as error:  # noqa: BLE001 # Mark the claimed task as failed if dispatch raises.
                self._record_failure(task_id, error)
                break

            self._running[future] = task_id
            logger.info(
                "Simulation task dispatched: task_id=%s",
                task_id,
            )

    def collect_finished(self) -> None:
        with self._control_lock:
            self._collect_finished()

    def _collect_finished(self) -> None:
        for future, task_id in list(self._running.items()):
            if not future.done():
                continue

            try:
                result = future.result()

                if result["task_id"] != task_id:
                    raise ValueError("Process result has a different task ID.")

                if result["outcome"] not in ("completed", "rejected"):
                    raise ValueError("Process result has an invalid outcome.")

            except BaseException as error:  # noqa: BLE001 # Persist any exception carried by the worker future.
                self._record_failure(task_id, error)

            else:
                self.task_store.finish(
                    task_id,
                    status=result["outcome"],
                    result=result["result"],
                )
                logger.info(
                    "Simulation task stored: task_id=%s status=%s",
                    task_id,
                    result["outcome"],
                )

            del self._running[future]

    def _record_failure(
        self,
        task_id: str,
        error: BaseException,
    ) -> None:
        detail = f"{type(error).__name__}: {error}"

        self.task_store.finish(
            task_id,
            status="failed",
            error=detail,
        )

        self.last_error = detail
        self._accept_jobs = False

        logger.error(
            "Simulation task failed; dispatch paused: task_id=%s",
            task_id,
            exc_info=(type(error), error, error.__traceback__),
        )

    def renew_run(self, run_id: str) -> dict[str, object]:
        run_id = parse_run_id(run_id)

        with self._control_lock:
            if not self._accept_jobs or self.last_error is not None:
                raise TaskConflictError("Worker execution is paused.")

            if self._lease is None:
                raise TaskConflictError("Controller lease is not configured.")

            self.task_store.ensure_run_available(run_id)
            self._lease.renew(run_id)

            return {
                "run_id": run_id,
                "status": "active",
                "timeout_seconds": self._lease.timeout_seconds,
            }

    def register_task(
        self,
        payload: SimulationTask,
    ) -> tuple[bool, str]:
        task = parse_simulation_task(payload)

        with self._control_lock:
            if not self._accept_jobs or self.last_error is not None:
                raise TaskConflictError("Worker execution is paused.")

            if self._lease is not None and (
                task.get("run_id") is None
                or task.get("run_id") != self._lease.run_id
                or self._lease.expired_run_id() is not None
            ):
                raise TaskConflictError("A valid controller heartbeat is required.")

            return self.task_store.register(task)

    def _replace_executor(self) -> None:
        if self._executor_factory is None:
            return

        executor = self._executor_factory()
        self.executor = executor
        self._stop_processes = executor.kill_workers
        self._processes_stopped = False
        self._accept_jobs = True
        self.last_error = None

    def finish_run(self, run_id: str) -> dict[str, object]:
        run_id = parse_run_id(run_id)
        response: dict[str, object] = {"run_id": run_id, "status": "finished"}

        with self._control_lock:
            if self.task_store.is_run_finished(run_id):
                return response

            lease = self._lease
            if lease is None or lease.run_id != run_id:
                raise TaskConflictError("Cannot finish a run without its active lease.")

            self._collect_finished()
            if self.last_error is not None:
                raise TaskConflictError("The worker has a failed simulation task.")

            self.task_store.ensure_run_drained(run_id)
            self._accept_jobs = False

            try:
                self.executor.shutdown(wait=True)
                self._processes_stopped = True
                self._replace_executor()
                self.task_store.mark_run_finished(run_id)
            except Exception as error:
                self._accept_jobs = False
                self.last_error = f"Worker pool cleanup failed: {error}"
                logger.exception("Worker pool cleanup failed: run_id=%s", run_id)
                raise

            lease.release(run_id)
            self._lease_expiry_handled = False
            logger.info("Simulation run finished: run_id=%s", run_id)
            return response

    def cancel_run(self, run_id: str) -> dict[str, object]:
        run_id = parse_run_id(run_id)

        with self._control_lock:
            lease = self._lease
            if lease is not None:
                if lease.run_id is None:
                    count = self.task_store.cancel_run(run_id)
                    return {
                        "run_id": run_id,
                        "status": "cancelled",
                        "cancelled_tasks": count,
                        "restart_required": self._processes_stopped,
                    }
                if lease.run_id != run_id:
                    raise TaskConflictError("Cannot cancel another controller's run.")

            stop_processes = self._stop_processes
            if stop_processes is None:
                raise RuntimeError("Process termination is not configured.")

            self._collect_finished()
            count = self.task_store.cancel_run(run_id)
            self._accept_jobs = False

            try:
                if not self._processes_stopped:
                    stop_processes()
                    self._processes_stopped = True

                self._replace_executor()

            except Exception as error:
                self.last_error = f"Worker pool cleanup failed: {error}"
                logger.exception(
                    "Worker pool cleanup failed: run_id=%s",
                    run_id,
                )
                raise

            self._running.clear()
            if lease is not None:
                lease.release(run_id)
            self._lease_expiry_handled = False

            logger.info(
                "Simulation run cancelled: run_id=%s tasks=%d",
                run_id,
                count,
            )

            return {
                "run_id": run_id,
                "status": "cancelled",
                "cancelled_tasks": count,
                "restart_required": self._processes_stopped,
            }

    def stop(self) -> None:
        with self._control_lock:
            self._accept_jobs = False
            lease = self._lease
            run_id = None if lease is None else lease.run_id

            try:
                self._collect_finished()
                if run_id is not None:
                    self.task_store.cancel_run(run_id)
            finally:
                if not self._processes_stopped:
                    if self._stop_processes is None:
                        self.executor.shutdown(wait=True, cancel_futures=True)
                    else:
                        self._stop_processes()
                    self._processes_stopped = True

                self._running.clear()
                if lease is not None and run_id is not None:
                    lease.release(run_id)
