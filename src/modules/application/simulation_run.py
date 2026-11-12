import argparse
import os
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from uuid import uuid4

from src.config.config_logging import configure_application_logging
from src.config.simulation_settings import SimulationSettings
from src.modules.data_managment.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.runtime.cancellation import PipelineCancelledError
from src.modules.simulation.distributed.network_executor import (
    NetworkSimulationExecutor,
)
from src.modules.simulation.distributed.run_session import (
    NetworkRunSession,
)
from src.modules.simulation.distributed.worker_client import WorkerClient
from src.modules.simulation.distributed.worker_pool import WorkerPool
from src.modules.simulation.execution.contracts import SimulationExecutor
from src.modules.simulation.sim_pipeline import SimulationPipeline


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

    urls = list(
        dict.fromkeys(
            url.rstrip("/")
            for url in selected_urls
        )
    )

    if args.workers < 1:
        parser.error("--workers must be positive.")

    if args.check_workers and not urls:
        parser.error(
            "--check-workers requires at least one worker URL."
        )

    configure_application_logging()

    executor_factory: Callable[[], SimulationExecutor] | None = None
    workers = args.workers
    clients: list[WorkerClient] = []
    run_id = uuid4().hex

    if urls:
        token = os.environ.get("NN_AFM_WORKER_TOKEN", "")

        if len(token) < 32:
            parser.error(
                "Set NN_AFM_WORKER_TOKEN "
                "to the existing worker token."
            )

        clients = [
            WorkerClient(url, token)
            for url in urls
        ]
        fingerprint = build_simulation_metadata()["fingerprint"]

        probe = WorkerPool(clients, fingerprint)
        try:
            workers = probe.capacity
        finally:
            probe.shutdown(
                wait=True,
                cancel_futures=True,
            )

        print(
            f"Worker endpoints: {', '.join(urls)}",
            flush=True,
        )
        print(
            f"Configured simulation slots: {workers}",
            flush=True,
        )
        print(
            f"Setup fingerprint: {fingerprint}",
            flush=True,
        )
        print(
            f"Simulation run ID: {run_id}",
            flush=True,
        )

        def create_executor() -> SimulationExecutor:
            return NetworkSimulationExecutor(
                WorkerPool(clients, fingerprint),
                run_id=run_id,
            )

        executor_factory = create_executor

    if args.check_workers:
        print(
            "Worker configuration check completed; "
            "no simulation submitted."
        )
        return

    from src.modules.gui.userinterface import MyUserInterface

    pipeline = SimulationPipeline(
        design_combinations=settings.design_combinations,
        start_eduvpn=settings.start_eduvpn,
        gen_type=settings.generator_type,
        num_workers=workers,
        ui_factory=MyUserInterface,
        executor_factory=executor_factory,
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

    with (session if session is not None else nullcontext()):
        try:
            pipeline.start()

        except PipelineCancelledError:
            if session is not None:
                session.raise_if_failed()
            return

        if session is not None:
            session.raise_if_failed()
