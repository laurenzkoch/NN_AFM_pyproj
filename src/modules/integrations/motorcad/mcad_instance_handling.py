from __future__ import annotations

import logging
import os
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.util import Finalize
from pathlib import Path
from threading import Timer
from time import perf_counter

from src.config.config_logging import setup_worker_logging
from src.config.config_paths import PATH_MCAD_BASEFILE
from src.modules.data_management.temp_files import create_temp_file_copy
from src.modules.integrations.motorcad.mcad_errors import (
    MCADCleanupError,
)
from src.modules.integrations.motorcad.mcad_processing import MCADProcessor
from src.modules.runtime.processes.worker_job import protect_worker_process_tree

logger = logging.getLogger(__name__)

_mcad_instance: MCADProcessor | None = None
MAX_LOAD_POINTS_PER_INSTANCE: int = 500
MCAD_SHUTDOWN_TIMEOUT_SECONDS: float = 30.0
MCAD_SHUTDOWN_TIMEOUT_EXIT_CODE: int = 124

_completed_load_points: int = 0
_restart_log_queue: ProcessQueue[logging.LogRecord] | None = None
_restart_temp_root: Path | None = None
_cleanup_registered: bool = False


def init_mcad_instance(
    log_queue: ProcessQueue[logging.LogRecord],
    temp_root: Path | None = None,
) -> None:
    global _mcad_instance
    global _completed_load_points, _restart_log_queue, _restart_temp_root
    global _cleanup_registered

    _completed_load_points = 0
    _restart_log_queue = log_queue
    _restart_temp_root = temp_root

    setup_worker_logging(log_queue)
    started = perf_counter()
    phase = "process_protection"

    logger.info(
        "Worker initialization started: pid=%d temp_root=%s",
        os.getpid(),
        temp_root,
    )

    try:
        protect_worker_process_tree()

        if not _cleanup_registered:
            Finalize(
                None,
                _finalize_mcad_instance,
                exitpriority=20,
            )
            _cleanup_registered = True

        phase = "instance_creation"

        if _mcad_instance is None:
            _mcad_instance = MCADProcessor()

        instance = get_mcad_instance()

        phase = "instance_configuration"
        instance.start()

        phase = "model_loading"
        open_mcad_file(
            instance,
            temp_root=temp_root,
        )

    except BaseException:
        logger.exception(
            "Worker initialization failed: phase=%s elapsed_s=%.3f",
            phase,
            perf_counter() - started,
        )

        shutdown_mcad_instance()
        raise

    logger.info(
        "Worker initialization completed: elapsed_s=%.3f",
        perf_counter() - started,
    )


def prepare_mcad_instance() -> None:
    if _completed_load_points < MAX_LOAD_POINTS_PER_INSTANCE:
        return

    log_queue = _restart_log_queue
    if log_queue is None:
        raise RuntimeError("Motor-CAD restart context is missing.")

    logger.info(
        "Motor-CAD recycling started: pid=%d load_points=%d limit=%d",
        os.getpid(),
        _completed_load_points,
        MAX_LOAD_POINTS_PER_INSTANCE,
    )

    shutdown_mcad_instance(raise_on_error=True)
    init_mcad_instance(log_queue, _restart_temp_root)

    logger.info(
        "Motor-CAD recycling completed: pid=%d",
        os.getpid(),
    )


def record_mcad_load_point() -> None:
    global _completed_load_points
    _completed_load_points += 1


def get_mcad_instance() -> MCADProcessor:
    if _mcad_instance is None:
        logger.error("Worker MCAD instance not initialized.")
        raise RuntimeError("Worker MCAD instance not initialized.")

    return _mcad_instance


def _finalize_mcad_instance() -> None:
    """Bound the Motor-CAD cleanup when an owned pool process exits."""
    if _mcad_instance is None:
        return

    watchdog = Timer(
        MCAD_SHUTDOWN_TIMEOUT_SECONDS,
        os._exit,
        args=(MCAD_SHUTDOWN_TIMEOUT_EXIT_CODE,),
    )
    watchdog.daemon = True
    watchdog.start()

    try:
        logger.info(
            "Motor-CAD final shutdown: pid=%d timeout_s=%.1f",
            os.getpid(),
            MCAD_SHUTDOWN_TIMEOUT_SECONDS,
        )
        shutdown_mcad_instance()
    finally:
        watchdog.cancel()


def shutdown_mcad_instance(
    *,
    raise_on_error: bool = False,
) -> None:
    global _mcad_instance

    instance = _mcad_instance
    _mcad_instance = None

    if instance is None:
        logger.debug("No registered Motor-CAD instance to close.")
        return

    started = perf_counter()

    logger.info("Worker Motor-CAD cleanup started.")

    try:
        instance.close()

    except Exception as exc:
        logger.exception(
            "Worker Motor-CAD cleanup failed: elapsed_s=%.3f",
            perf_counter() - started,
        )

        if raise_on_error:
            raise MCADCleanupError(
                "Worker could not close its Motor-CAD instance."
            ) from exc

    else:
        logger.info(
            "Worker Motor-CAD cleanup completed: elapsed_s=%.3f",
            perf_counter() - started,
        )


def open_mcad_file(
    mcad_instance: MCADProcessor,
    *,
    temp_root: Path | None = None,
) -> None:
    file_path: Path = create_temp_file_copy(
        Path(PATH_MCAD_BASEFILE),
        temp_root=temp_root,
    )
    mcad_instance.open_motorcad_file(file_path)
