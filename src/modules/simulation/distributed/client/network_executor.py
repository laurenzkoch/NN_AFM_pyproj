"""Expose network tasks with the existing simulation result types."""

import logging
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from uuid import uuid4

from src.config.config_mcad_parameters import MCAD_RESULT_PARAMETERS
from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.simulation.distributed.client.result_decoding import (
    decode_load_result,
    decode_reference_result,
)
from src.modules.simulation.distributed.client.worker_client import (
    WorkerClient,
    WorkerClientError,
    WorkerConnectionError,
)
from src.modules.simulation.distributed.client.worker_pool import WorkerPool
from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    TaskKind,
    parse_run_id,
)
from src.modules.simulation.execution.contracts import AcknowledgedResultFuture

logger = logging.getLogger(__name__)


def _convert_future[ResultT](
    source: Future[dict[str, object]],
    decode: Callable[[dict[str, object]], ResultT],
    *,
    target: Future[ResultT] | None = None,
) -> Future[ResultT]:
    resolved: Future[ResultT] = Future() if target is None else target

    def complete(finished: Future[dict[str, object]]) -> None:
        if finished.cancelled():
            resolved.cancel()
            return

        if not resolved.set_running_or_notify_cancel():
            return

        try:
            result = decode(finished.result())
        except BaseException as error:  # noqa: BLE001 # Forward any failure so the target future always completes.
            resolved.set_exception(error)
        else:
            resolved.set_result(result)

    source.add_done_callback(complete)
    return resolved


class NetworkSimulationExecutor:
    def __init__(
        self,
        pool: WorkerPool,
        *,
        run_id: str | None = None,
    ) -> None:
        self.pool = pool
        self.run_id = parse_run_id(uuid4().hex if run_id is None else run_id)

    def _submit(
        self,
        kind: TaskKind,
        parameters: dict[str, float],
        log_context: str,
        *,
        on_completed: Callable[[WorkerClient, str], None] | None = None,
    ) -> Future[dict[str, object]]:
        task = SimulationTask(
            protocol_version=2,
            run_id=self.run_id,
            task_id=f"simulation-{kind}-{uuid4().hex}",
            kind=kind,
            setup_fingerprint=self.pool.setup_fingerprint,
            parameters=parameters,
        )

        logger.info(
            "Scheduling network simulation: %s run_id=%s task_id=%s kind=%s",
            log_context,
            self.run_id,
            task["task_id"],
            kind,
        )

        future = self.pool.submit(task, on_completed=on_completed)
        task_id = task["task_id"]

        future.add_done_callback(lambda finished: self.pool.release_completed(task_id))

        return future

    def _submit_acknowledgeable[ResultT](
        self,
        kind: TaskKind,
        parameters: dict[str, float],
        log_context: str,
        decode: Callable[[dict[str, object]], ResultT],
    ) -> Future[ResultT]:
        target: AcknowledgedResultFuture[ResultT] = AcknowledgedResultFuture()

        def attach_acknowledgement(client: WorkerClient, task_id: str) -> None:
            target.set_acknowledgement(
                partial(self._acknowledge_result, client, task_id)
            )

        return _convert_future(
            self._submit(
                kind,
                parameters,
                log_context,
                on_completed=attach_acknowledgement,
            ),
            decode,
            target=target,
        )

    def submit_reference(
        self,
        parameters: dict[str, float],
        *,
        log_context: str = "",
    ) -> Future[ReferenceRunResult | None]:
        return self._submit_acknowledgeable(
            "reference",
            parameters,
            log_context,
            decode_reference_result,
        )

    def submit_load(
        self,
        parameters: dict[str, float],
        *,
        log_context: str = "",
    ) -> Future[tuple[list[float] | None, bool]]:
        return self._submit_acknowledgeable(
            "load",
            parameters,
            log_context,
            lambda response: decode_load_result(
                response,
                expected_columns=len(MCAD_RESULT_PARAMETERS),
            ),
        )

    def _acknowledge_result(self, client: WorkerClient, task_id: str) -> None:
        try:
            try:
                client.acknowledge_task(self.run_id, task_id)
            except WorkerConnectionError:
                client.acknowledge_task(self.run_id, task_id)
        except WorkerClientError as error:
            logger.warning(
                "Worker result consumed but acknowledgement is unconfirmed: "
                "run_id=%s task_id=%s worker=%s detail=%s",
                self.run_id,
                task_id,
                client.base_url,
                error,
            )

    def shutdown(self, *, wait: bool = True) -> None:
        self.pool.shutdown(wait=wait, cancel_futures=True)

    def abort(self) -> None:
        self.pool.abort_run(self.run_id)
