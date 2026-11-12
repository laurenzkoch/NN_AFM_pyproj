"""Local process-pool implementation of the simulation executor."""

import logging
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path

from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.process.motor_cad_processes import mcad_instance_handling
from src.modules.simulation.execution import workers

class LocalSimulationExecutor:
    def __init__(self, pool: ProcessPoolExecutor) -> None:
        self.pool = pool

    def submit_reference(
            self,
            parameters: dict[str, float],
            *,
            log_context: str = "",
    ) -> Future[ReferenceRunResult | None]:
        return self.pool.submit(
            workers.execute_reference_simulation,
            parameters,
            log_context=log_context,
        )

    def submit_load(
            self,
            parameters: dict[str, float],
            *,
            log_context: str = "",
    ) -> Future[tuple[list[float] | None, bool]]:
        return self.pool.submit(
            workers.execute_simulation,
            parameters,
            log_context=log_context,
        )

    def shutdown(self, *, wait: bool = True) -> None:
        self.pool.shutdown(wait=wait)

    def abort(self) -> None:
        self.pool.kill_workers()

def create_local_executor(
    *,
    num_workers: int,
    log_queue: ProcessQueue[logging.LogRecord],
    temp_root: Path | None,
) -> LocalSimulationExecutor:
    pool = ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=mcad_instance_handling.init_mcad_instance,
        initargs=(log_queue, temp_root),
    )

    return LocalSimulationExecutor(pool)