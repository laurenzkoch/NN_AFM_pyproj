"""Run one geometry and one operating point through an HTTP worker."""

import argparse
import csv
import multiprocessing
import os
from uuid import uuid4

from src.config.config_logging import configure_application_logging
from src.config.config_mcad_parameters import CSV_PARAMETERS
from src.config.config_paths import PATH_DATA
from src.modules.data_managment.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.distributed.network_executor import (
    NetworkSimulationExecutor,
)
from src.modules.simulation.distributed.run_session import (
    NetworkRunSession,
)
from src.modules.simulation.distributed.worker_client import WorkerClient
from src.modules.simulation.distributed.worker_pool import WorkerPool
from src.modules.simulation.generators.machine_generator import (
    AFMMachineGenerator,
)
from src.modules.simulation.generators.map_generator import map_generator
from src.modules.simulation.simulation import MCADSimulation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", action="append", required=True)
    parser.add_argument("--points", type=int, default=1)
    args = parser.parse_args()

    token = os.environ.get("NN_AFM_WORKER_TOKEN", "")
    if len(token) < 32:
        parser.error("Set the existing NN_AFM_WORKER_TOKEN.")

    configure_application_logging()

    urls = list(dict.fromkeys(args.url))
    clients = [WorkerClient(url, token) for url in urls]
    fingerprint = build_simulation_metadata()["fingerprint"]

    output_directory = (
        PATH_DATA
        / "manual_checks"
        / "network_simulation"
        / uuid4().hex
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    csv_path = output_directory / "single_point.csv"

    full_map = map_generator()

    if not 1 <= args.points <= len(full_map):
        parser.error(
            f"--points must be between 1 and {len(full_map)}."
        )

    start_index = (len(full_map) - args.points) // 2
    operating_map = full_map[
        start_index:start_index + args.points
    ].copy()

    generator = AFMMachineGenerator(
        num_base_designs=1,
        num_lam_designs=1,
    )

    run_id = uuid4().hex
    cancellation = CancellationToken()

    def create_executor() -> NetworkSimulationExecutor:
        return NetworkSimulationExecutor(
            WorkerPool(clients, fingerprint),
            run_id=run_id,
        )

    context = multiprocessing.get_context("spawn")
    progress_queue = context.Queue()
    log_queue = context.Queue()

    try:
        simulation = MCADSimulation(
            geometry_generator=generator.get_generator(_type="v2"),
            operating_map=operating_map,
            batch_size=len(operating_map),
            progress_queue=progress_queue,
            log_queue=log_queue,
            csv_path=csv_path,
            num_workers=len(operating_map),
            executor_factory=create_executor,
            cache_directory=output_directory,
            cancellation=cancellation,
        )

        print(f"Worker endpoints: {', '.join(urls)}", flush=True)
        print(
            f"Operating points: {len(operating_map)}",
            flush=True,
        )
        print(
            "Coordinates [speed_norm, Jq, Jd]:",
            operating_map.tolist(),
            flush=True,
        )
        print(f"Test CSV: {csv_path}", flush=True)

        with NetworkRunSession(
            clients,
            run_id,
            on_failure=cancellation.request,
            is_cancelled=cancellation.is_requested,
        ) as session:
            simulation.prepare_output()
            simulation.run()
            session.raise_if_failed()

        row_count = 0

        with csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file, delimiter=";")

            if next(reader, None) != CSV_PARAMETERS:
                raise RuntimeError(
                    "The test CSV has an unexpected schema."
                )

            for cells in reader:
                if not cells:
                    continue

                if len(cells) != len(CSV_PARAMETERS):
                    raise RuntimeError(
                        "The test CSV contains an incomplete row."
                    )

                row_count += 1

        if row_count != len(operating_map):
            raise RuntimeError(
                f"Expected {len(operating_map)} simulated rows, "
                f"found {row_count}."
            )

        print(f"CSV rows verified: {row_count}", flush=True)
        print(
            "Network simulation and CSV output completed.",
            flush=True,
        )

    finally:
        progress_queue.close()
        progress_queue.join_thread()
        log_queue.close()
        log_queue.join_thread()


if __name__ == "__main__":
    main()