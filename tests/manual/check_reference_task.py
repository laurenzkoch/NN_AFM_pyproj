"""Run one real reference task in a dedicated simulation process."""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.config.config_logging import setup_main_logging
from src.config.config_mcad_parameters import REFERENCE_SPEED_RPM
from src.modules.data_managment.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.simulation.distributed.contracts import SimulationTask
from src.modules.simulation.distributed.task_execution import (
    execute_simulation_task,
    initialize_task_worker,
)


def main() -> None:
    metadata = build_simulation_metadata()

    task = SimulationTask(
        protocol_version=1,
        task_id=f"reference-check-{uuid4().hex}",
        kind="reference",
        setup_fingerprint=metadata["fingerprint"],
        parameters={"ShaftSpeed": REFERENCE_SPEED_RPM},
    )

    context = get_context("spawn")
    log_queue: ProcessQueue[logging.LogRecord] = context.Queue()
    listener = setup_main_logging(log_queue)

    try:
        with TemporaryDirectory(
            prefix="NN_AFM_task_check_"
        ) as directory:
            with ProcessPoolExecutor(
                max_workers=1,
                mp_context=context,
                initializer=initialize_task_worker,
                initargs=(
                    log_queue,
                    Path(directory),
                    metadata["fingerprint"],
                ),
            ) as executor:
                result = executor.submit(
                    execute_simulation_task,
                    task,
                ).result()

                print(
                    json.dumps(result, indent=2, allow_nan=False),
                    flush=True,
                )
    finally:
        listener.stop()

        for handler in listener.handlers:
            handler.close()

        log_queue.close()
        log_queue.join_thread()


if __name__ == "__main__":
    main()