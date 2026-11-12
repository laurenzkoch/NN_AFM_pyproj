"""Create local executors and enforce shutdown on errors."""

import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from time import perf_counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from src.modules.simulation.execution.contracts import SimulationExecutor

logger = logging.getLogger(__name__)


def abort_executor(
    executor: SimulationExecutor,
    log_context: str,
) -> None:
    started: float = perf_counter()

    logger.warning(
        "Stopping simulation executor after error: %s",
        log_context,
    )

    try:
        executor.abort()
    except (OSError, RuntimeError) as cleanup_error:
        logger.exception(
            "Simulation executor termination failed: %s detail=%s",
            log_context,
            cleanup_error,
        )
        raise RuntimeError(
            "Simulation stop was not confirmed; "
            "check the worker servers."
        ) from cleanup_error
    else:
        logger.info(
            "Simulation executor termination completed: "
            "%s elapsed_s=%.3f",
            log_context,
            perf_counter() - started,
        )

@contextmanager
def managed_executor(
    factory: Callable[[], SimulationExecutor],
    *,
    log_context: str,
) -> Iterator[SimulationExecutor]:
    logger.info("Creating simulation executor: %s", log_context)

    try:
        executor = factory()
    except BaseException:
        logger.exception(
            "Simulation executor creation failed: %s",
            log_context,
        )
        raise

    logger.info("Simulation executor created: %s", log_context)

    try:
        yield executor
    except BaseException:
        logger.exception(
            "Simulation execution interrupted: %s",
            log_context,
        )
        abort_executor(executor, log_context)
        raise
    else:
        try:
            executor.shutdown(wait=True)
        except BaseException:
            logger.exception(
                "Simulation executor shutdown failed: %s",
                log_context,
            )
            abort_executor(executor, log_context)
            raise

        logger.info("Simulation executor closed: %s", log_context)