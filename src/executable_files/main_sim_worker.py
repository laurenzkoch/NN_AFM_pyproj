"""Run the HTTP worker and its local Motor-CAD process pool."""

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config.config_logging import setup_main_logging
from src.modules.data_managment.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.simulation.distributed.task_execution import (
    initialize_task_worker,
)
from src.modules.simulation.distributed.task_store import TaskStore
from src.modules.simulation.distributed.worker_lock import (
    worker_database_lock,
)
from src.modules.simulation.distributed.worker_runtime import WorkerRuntime
from src.modules.simulation.distributed.worker_server import (
    create_worker_server,
)
from src.modules.simulation.distributed.run_lease import RunLease


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/distributed_worker/tasks.sqlite3"),
    )
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")

    if args.workers < 1:
        parser.error("--workers must be positive.")

    token = os.environ.get("NN_AFM_WORKER_TOKEN", "")

    if len(token) < 32:
        parser.error(
            "Set NN_AFM_WORKER_TOKEN to at least 32 characters."
        )

    metadata = build_simulation_metadata()
    fingerprint = metadata["fingerprint"]
    database_path = args.database.resolve()

    with worker_database_lock(database_path):

        task_store = TaskStore(database_path)

        context = get_context("spawn")
        log_queue: ProcessQueue[logging.LogRecord] = context.Queue()
        listener = setup_main_logging(log_queue)

        try:
            interrupted = task_store.mark_interrupted_tasks()

            if interrupted:
                logging.getLogger(__name__).warning(
                    "Marked interrupted tasks as failed: count=%d",
                    interrupted,
                )

            with TemporaryDirectory(
                    prefix="NN_AFM_worker_"
            ) as directory:
                executor = ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=context,
                    initializer=initialize_task_worker,
                    initargs=(
                        log_queue,
                        Path(directory),
                        fingerprint,
                    ),
                )

                runtime = WorkerRuntime(
                    task_store=task_store,
                    executor=executor,
                    setup_fingerprint=fingerprint,
                    max_workers=args.workers,
                    stop_processes=executor.kill_workers,
                    lease=RunLease(timeout_seconds=300.0),
                )

                try:
                    with create_worker_server(
                            host=args.host,
                            port=args.port,
                            database_path=database_path,
                            token=token,
                            setup_fingerprint=fingerprint,
                            on_tick=runtime.tick,
                            runtime_status=runtime.status,
                            cancel_run=runtime.cancel_run,
                            renew_run=runtime.renew_run,
                            register_task=runtime.register_task,
                    ) as server:
                        print(
                            f"Worker listening on {args.host}:{args.port}; "
                            f"workers={args.workers}; setup={fingerprint}",
                            flush=True,
                        )

                        try:
                            server.serve_forever(poll_interval=0.2)
                        except KeyboardInterrupt:
                            print(
                                "Stopping; waiting for submitted tasks.",
                                flush=True,
                            )

                finally:
                    runtime.stop()
                    executor.shutdown(
                        wait=True,
                        cancel_futures=True,
                    )
                    runtime.collect_finished()

        finally:
            listener.stop()

            for handler in listener.handlers:
                handler.close()

            log_queue.close()
            log_queue.join_thread()


if __name__ == "__main__":
    main()
