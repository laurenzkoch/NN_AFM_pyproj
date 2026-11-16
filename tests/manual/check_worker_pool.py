"""Submit a real reference task through the network adapter."""

import argparse
import os

from src.config.config_logging import configure_application_logging
from src.config.config_mcad_parameters import REFERENCE_SPEED_RPM
from src.modules.data_management.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.runtime.cancellation import CancellationToken
from src.modules.simulation.distributed.client.network_executor import (
    NetworkSimulationExecutor,
)
from src.modules.simulation.distributed.client.run_session import (
    NetworkRunSession,
)
from src.modules.simulation.distributed.client.worker_client import WorkerClient
from src.modules.simulation.distributed.client.worker_pool import WorkerPool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", action="append", required=True)
    args = parser.parse_args()

    urls = list(dict.fromkeys(args.url))
    token = os.environ.get("NN_AFM_WORKER_TOKEN", "")

    configure_application_logging()
    fingerprint = build_simulation_metadata()["fingerprint"]

    clients = [WorkerClient(url, token) for url in urls]
    pool = WorkerPool(clients, fingerprint)
    cancellation = CancellationToken()
    executor = NetworkSimulationExecutor(pool)

    try:
        print(f"Configured simulation slots: {pool.capacity}", flush=True)

        with NetworkRunSession(
            clients,
            executor.run_id,
            on_failure=cancellation.request,
            is_cancelled=cancellation.is_requested,
        ) as session:
            future = executor.submit_reference(
                {"ShaftSpeed": REFERENCE_SPEED_RPM},
                log_context="manual-reference-check",
            )
            reference = future.result()
            session.raise_if_failed()

        if reference is None:
            raise RuntimeError("The reference task was rejected.")

        print("Decoded reference:", reference)
        print(
            "Calculated base speed at 400 V:",
            reference.calculate_base_speed_rpm(400.0),
            "rpm",
        )
    finally:
        executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
