"""Expose network tasks with the existing simulation result types."""

import logging
from collections.abc import Callable
from concurrent.futures import Future
from typing import TypeVar
from uuid import uuid4

from src.config.config_mcad_parameters import MCAD_RESULT_PARAMETERS
from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    TaskKind,
    parse_run_id,
)
from src.modules.simulation.distributed.result_decoding import (
    decode_load_result,
    decode_reference_result,
)
from src.modules.simulation.distributed.worker_pool import WorkerPool

logger = logging.getLogger(__name__)
ResultT = TypeVar("ResultT")


def _convert_future(
        source: Future[dict[str, object]],
        decode: Callable[[dict[str, object]], ResultT],
) -> Future[ResultT]:
    target: Future[ResultT] = Future()

    def complete(finished: Future[dict[str, object]]) -> None:
        if finished.cancelled():
            target.cancel()
            return

        if not target.set_running_or_notify_cancel():
            return

        try:
            result = decode(finished.result())
        except BaseException as error:
            target.set_exception(error)
        else:
            target.set_result(result)

    source.add_done_callback(complete)
    return target


class NetworkSimulationExecutor:
    def __init__(
            self,
            pool: WorkerPool,
            *,
            run_id: str | None = None,
    ) -> None:
        self.pool = pool
        self.run_id = parse_run_id(
            uuid4().hex if run_id is None else run_id
        )

    def _submit(
            self,
            kind: TaskKind,
            parameters: dict[str, float],
            log_context: str,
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
            "Scheduling network simulation: "
            "%s run_id=%s task_id=%s kind=%s",
            log_context,
            self.run_id,
            task["task_id"],
            kind,
        )

        future = self.pool.submit(task)
        task_id = task["task_id"]

        future.add_done_callback(
            lambda finished: self.pool.release_completed(task_id)
        )

        return future

    def submit_reference(
            self,
            parameters: dict[str, float],
            *,
            log_context: str = "",
    ) -> Future[ReferenceRunResult | None]:
        return _convert_future(
            self._submit("reference", parameters, log_context),
            decode_reference_result,
        )

    def submit_load(
            self,
            parameters: dict[str, float],
            *,
            log_context: str = "",
    ) -> Future[tuple[list[float] | None, bool]]:
        return _convert_future(
            self._submit("load", parameters, log_context),
            lambda response: decode_load_result(
                response,
                expected_columns=len(MCAD_RESULT_PARAMETERS),
            ),
        )

    def shutdown(self, *, wait: bool = True) -> None:
        self.pool.shutdown(wait=wait, cancel_futures=True)

    def abort(self) -> None:
        self.pool.abort_run(self.run_id)
