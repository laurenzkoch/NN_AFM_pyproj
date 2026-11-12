"""Reuse a compatible CSV result without submitting a simulation task."""

import logging
from collections.abc import Callable

from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.results.result_cache import ResultCache

logger = logging.getLogger(__name__)


def reuse_known_result(
    parameters: dict[str, float],
    *,
    result_cache: ResultCache,
    cancellation: CancellationToken,
    report_progress: Callable[[str, int], None],
    log_context: str,
) -> bool:
    cancellation.raise_if_requested()

    known = result_cache.find_known_result(parameters)

    cancellation.raise_if_requested()

    if known is None:
        return False

    logger.debug(
        "Reusing existing result: %s source=%s row_index=%d",
        log_context,
        known.source,
        known.row_index,
    )

    destination: str = result_cache.csv_path.resolve().as_posix()

    if known.source == destination:
        report_progress("existing", 1)
        return True

    cancellation.raise_if_requested()

    result_cache.append_result(known.values)
    report_progress("copied", 1)

    return True
