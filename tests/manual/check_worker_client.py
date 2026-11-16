"""Check worker health or fetch an existing task without submitting work."""

import argparse
import json
import os

from src.modules.data_management.simulation_metadata import (
    build_simulation_metadata,
)
from src.modules.simulation.distributed.client.worker_client import WorkerClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--task-id", default=None)
    args = parser.parse_args()

    client = WorkerClient(
        args.url,
        os.environ.get("NN_AFM_WORKER_TOKEN", ""),
    )

    fingerprint = build_simulation_metadata()["fingerprint"]

    print(
        json.dumps(
            client.health(fingerprint),
            indent=2,
            allow_nan=False,
        )
    )

    if args.task_id is not None:
        print(
            json.dumps(
                client.get_task(args.task_id),
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
