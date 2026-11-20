"""Validate and immediately persist one completed load-point result."""

import logging
from collections.abc import Callable
from time import perf_counter

from src.config.config_mcad_parameters import (
    MCAD_RESULT_PARAMETERS,
    REFERENCE_CSV_PARAMETERS,
)
from src.modules.integrations.motorcad.mcad_errors import (
    MCADResultError,
)
from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.execution.contracts import AcknowledgedResultFuture
from src.modules.simulation.results.result_cache import ResultCache
from src.modules.simulation.simulation_types import PendingRequest

logger = logging.getLogger(__name__)


def store_load_result(
    request: PendingRequest,
    *,
    result_cache: ResultCache,
    cancellation: CancellationToken,
    report_progress: Callable[[str, int], None],
) -> None:
    try:
        row, succeeded = request.future.result()
    except BaseException as exc:
        logger.error(
            "Load task result failed: %s turnaround_s=%.3f error_type=%s detail=%s",
            request.log_context,
            perf_counter() - request.submitted_at,
            type(exc).__name__,
            exc,
        )
        raise

    if not succeeded:
        report_progress("dropped", request.count)
        logger.warning(
            "Load task rejected: %s count=%d",
            request.log_context,
            request.count,
        )
        return

    if row is None:
        raise MCADResultError(
            f"Successful load task returned no results: {request.log_context}"
        )

    cancellation.raise_if_requested()

    if len(row) != len(MCAD_RESULT_PARAMETERS):
        raise MCADResultError(
            "Wrong Motor-CAD result width: "
            f"{request.log_context}; "
            f"expected={len(MCAD_RESULT_PARAMETERS)}, "
            f"actual={len(row)}"
        )

    reference_values: dict[str, float] = request.operating_point.csv_reference_values()

    csv_row: list[float] = [
        *row,
        *(reference_values[name] for name in REFERENCE_CSV_PARAMETERS),
    ]

    try:
        result_cache.append_result(csv_row)
    except Exception:
        logger.exception(
            "Could not store load result: %s csv=%s",
            request.log_context,
            result_cache.csv_path,
        )
        raise

    if isinstance(request.future, AcknowledgedResultFuture):
        request.future.acknowledge_consumed_result()

    logger.debug(
        "Load result stored: %s turnaround_s=%.3f count=%d csv=%s",
        request.log_context,
        perf_counter() - request.submitted_at,
        request.count,
        result_cache.csv_path,
    )

    report_progress("simulated", request.count)
