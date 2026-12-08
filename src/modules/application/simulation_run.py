import argparse
import logging
import os
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from time import monotonic, sleep
from uuid import uuid4

from src.config.config_logging import configure_application_logging
from src.config.simulation_settings import SimulationSettings
from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    build_simulation_metadata,
)
from src.modules.integrations.eduvpn import EDUVPNProcessor
from src.modules.runtime.cancellation import PipelineCancelledError
from src.modules.simulation.distributed.client.run_session import (
    NetworkRunSession,
)
from src.modules.simulation.distributed.client.worker_client import (
    WorkerClient,
    WorkerConnectionError,
)
from src.modules.simulation.distributed.client.worker_pool import WorkerPool
from src.modules.simulation.execution.contracts import SimulationExecutor
from src.modules.simulation.sim_pipeline import SimulationPipeline

logger = logging.getLogger(__name__)
WORKER_STARTUP_TIMEOUT_SECONDS: float = 60.0


class SimulationArguments(argparse.Namespace):
    worker_url: list[str] | None
    local: bool
    workers: int
    check_workers: bool


def run_simulation(
    settings: SimulationSettings,
    argv: Sequence[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--worker-url",
        action="append",
        default=None,
    )
    mode.add_argument("--local", action="store_true")

    parser.add_argument(
        "--workers",
        type=int,
        default=settings.local_workers,
    )
    parser.add_argument("--check-workers", action="store_true")

    args = SimulationArguments()
    parser.parse_args(argv, namespace=args)

    if args.local:
        selected_urls: tuple[str, ...] = ()
    elif args.worker_url is None:
        selected_urls = settings.worker_urls
    else:
        selected_urls = tuple(args.worker_url)

    urls = list(dict.fromkeys(url.rstrip("/") for url in selected_urls))

    if args.workers < 1:
        parser.error("--workers must be positive.")

    if args.check_workers and not urls:
        parser.error("--check-workers requires at least one worker URL.")

    configure_application_logging()

    token = os.environ.get("NN_AFM_WORKER_TOKEN", "") if urls else ""
    if urls and len(token) < 32:
        parser.error("Set NN_AFM_WORKER_TOKEN to the existing worker token.")

    clients = [WorkerClient(url, token) for url in urls]
    start_vpn = bool(clients) and settings.start_eduvpn

    with EDUVPNProcessor() if start_vpn else nullcontext():
        _run_configured_simulation(
            settings, args, clients, wait_for_connection=start_vpn
        )


def _open_worker_probe(
    clients: list[WorkerClient],
    fingerprint: str,
    *,
    wait_for_connection: bool,
) -> WorkerPool:
    if not wait_for_connection:
        return WorkerPool(clients, fingerprint)

    logger.info("Waiting for worker endpoints after starting eduVPN")
    deadline = monotonic() + WORKER_STARTUP_TIMEOUT_SECONDS

    while True:
        try:
            return WorkerPool(clients, fingerprint)
        except WorkerConnectionError as error:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise WorkerConnectionError(
                    f"Worker startup timeout after eduVPN: {error}"
                ) from error
            sleep(min(1.0, remaining))


def _run_configured_simulation(
    settings: SimulationSettings,
    args: SimulationArguments,
    clients: list[WorkerClient],
    *,
    wait_for_connection: bool,
) -> None:
    executor_factory: Callable[[], SimulationExecutor] | None = None
    workers = args.workers
    run_id = uuid4().hex
    setup_metadata: SimulationMetadata | None = None

    if clients:
        setup_metadata = build_simulation_metadata()
        fingerprint = setup_metadata["fingerprint"]

        probe = _open_worker_probe(
            clients,
            fingerprint,
            wait_for_connection=wait_for_connection,
        )
        try:
            workers = probe.capacity
        finally:
            probe.shutdown(
                wait=True,
                cancel_futures=True,
            )

    if args.check_workers:
        print("Worker configuration check completed; no simulation submitted.")
        return

    from src.modules.gui.userinterface import MyUserInterface

    pipeline = SimulationPipeline(
        design_combinations=settings.design_combinations,
        start_eduvpn=False,
        gen_type=settings.generator_type,
        num_workers=workers,
        ui_factory=MyUserInterface,
        executor_factory=executor_factory,
        timeouts=settings.timeouts,
        setup_metadata=setup_metadata,
        csv_paths=settings.csv_paths,
    )

    session: NetworkRunSession | None = None

    if clients:
        session = NetworkRunSession(
            clients,
            run_id,
            on_failure=pipeline.request_cancel,
            is_cancelled=pipeline.cancellation.is_requested,
            interval_seconds=settings.heartbeat_interval_seconds,
        )

    with session if session is not None else nullcontext():
        try:
            pipeline.start()

        except PipelineCancelledError:
            if session is not None:
                session.raise_if_failed()
            return

        if session is not None:
            session.raise_if_failed()
            session.close(completed=True)
