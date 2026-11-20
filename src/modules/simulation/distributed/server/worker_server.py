"""Accept and persist simulation tasks; execution is connected separately."""

import json
import logging
import secrets
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_run_id,
    parse_simulation_task,
)
from src.modules.simulation.distributed.server.run_lease import RunLeaseError
from src.modules.simulation.distributed.server.task_store import (
    TaskConflictError,
    TaskStore,
)

logger = logging.getLogger(__name__)


def create_worker_server(
    *,
    host: str,
    port: int,
    database_path: Path,
    token: str,
    setup_fingerprint: str,
    on_tick: Callable[[], None] | None = None,
    runtime_status: Callable[[], dict[str, object]] | None = None,
    cancel_run: Callable[[str], dict[str, object]] | None = None,
    finish_run: Callable[[str], dict[str, object]] | None = None,
    renew_run: Callable[[str], dict[str, object]] | None = None,
    register_task: (Callable[[SimulationTask], tuple[bool, str]] | None) = None,
) -> ThreadingHTTPServer:
    if len(token) < 32:
        raise ValueError("The worker token must contain at least 32 characters.")

    task_store = TaskStore(database_path)

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10.0)

        def log_message(self, format: str, *args: object) -> None:
            logger.debug(
                "HTTP client=%s %s",
                self.client_address[0],
                format % args,
            )

        def _reply(
            self,
            status: int,
            payload: dict[str, object],
        ) -> None:
            body = json.dumps(
                payload,
                allow_nan=False,
            ).encode("utf-8")

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _authorized(self) -> bool:
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            expected = f"Bearer {token}".encode()

            if secrets.compare_digest(supplied, expected):
                return True

            self._reply(401, {"error": "Unauthorized"})
            return False

        def do_GET(self) -> None:
            path = urlsplit(self.path).path

            if path == "/health":
                self._reply(
                    200,
                    {
                        "service": "NN_AFM",
                        "status": "ok",
                        **(
                            {"execution_enabled": False}
                            if runtime_status is None
                            else runtime_status()
                        ),
                        "setup_fingerprint": setup_fingerprint,
                    },
                )
                return

            if not self._authorized():
                return

            if not path.startswith("/tasks/"):
                self._reply(404, {"error": "Unknown endpoint"})
                return

            task_id = unquote(path.removeprefix("/tasks/"))

            task_status = task_store.get(task_id)

            if task_status is None:
                self._reply(404, {"error": "Unknown task"})
            else:
                self._reply(200, task_status)

        def _acknowledge_task(self, raw_run_id: str, raw_task_id: str) -> None:
            try:
                run_id = parse_run_id(raw_run_id)
                task_id = unquote(raw_task_id)
                if not task_id.strip():
                    raise ValueError("The task ID must be a nonempty string.")

                found = task_store.acknowledge_result(run_id, task_id)
            except TaskConflictError as error:
                self._reply(409, {"error": str(error)})
                return
            except ValueError as error:
                self._reply(400, {"error": str(error)})
                return
            except Exception:
                logger.exception("Result acknowledgement failed")
                self._reply(500, {"error": "Result acknowledgement failed"})
                return

            if not found:
                self._reply(404, {"error": "Unknown task for this run"})
                return

            self._reply(
                200,
                {"run_id": run_id, "task_id": task_id, "acknowledged": True},
            )

        def do_POST(self) -> None:
            if not self._authorized():
                return

            path = urlsplit(self.path).path

            parts = path.split("/")
            if (
                len(parts) == 6
                and parts[1] == "runs"
                and parts[3] == "tasks"
                and parts[5] == "ack"
            ):
                self._acknowledge_task(parts[2], parts[4])
                return

            if path.startswith("/runs/") and path.endswith("/heartbeat"):
                if renew_run is None:
                    self._reply(
                        503,
                        {"error": "Controller heartbeat is not configured"},
                    )
                    return

                try:
                    run_id = parse_run_id(path[len("/runs/") : -len("/heartbeat")])
                    result = renew_run(run_id)

                except (TaskConflictError, RunLeaseError) as error:
                    self._reply(409, {"error": str(error)})

                except (TypeError, ValueError, TimeoutError) as error:
                    self._reply(400, {"error": str(error)})

                except Exception:
                    logger.exception("Controller heartbeat failed")
                    self._reply(
                        500,
                        {"error": "Controller heartbeat failed"},
                    )

                else:
                    self._reply(200, result)

                return

            if path.startswith("/runs/") and path.endswith("/finish"):
                if finish_run is None:
                    self._reply(503, {"error": "Run completion is not configured"})
                    return

                try:
                    run_id = parse_run_id(path[len("/runs/") : -len("/finish")])
                    result = finish_run(run_id)
                except TaskConflictError as error:
                    self._reply(409, {"error": str(error)})
                except ValueError as error:
                    self._reply(400, {"error": str(error)})
                except Exception:
                    logger.exception("Run completion failed")
                    self._reply(500, {"error": "Worker process shutdown failed"})
                else:
                    self._reply(200, result)
                return

            if path.startswith("/runs/") and path.endswith("/cancel"):
                if cancel_run is None:
                    self._reply(
                        503,
                        {"error": "Run cancellation is not configured"},
                    )
                    return

                try:
                    run_id = parse_run_id(path[len("/runs/") : -len("/cancel")])
                    result = cancel_run(run_id)

                except TaskConflictError as error:
                    self._reply(409, {"error": str(error)})

                except ValueError as error:
                    self._reply(400, {"error": str(error)})

                except Exception:
                    logger.exception("Run cancellation failed")
                    self._reply(
                        500,
                        {"error": "Worker process termination failed"},
                    )

                else:
                    self._reply(200, result)

                return

            if (
                runtime_status is not None
                and runtime_status().get("execution_enabled") is not True
            ):
                self._reply(
                    503,
                    {"error": "Worker execution is paused"},
                )
                return

            if path != "/tasks":
                self._reply(404, {"error": "Unknown endpoint"})
                return

            try:
                self.connection.settimeout(10)
                length = int(self.headers.get("Content-Length", "0"))

                if not 1 <= length <= 65536:
                    self._reply(
                        413,
                        {"error": "Expected 1 to 65536 body bytes"},
                    )
                    return

                task = parse_simulation_task(json.loads(self.rfile.read(length)))

                if task["setup_fingerprint"] != setup_fingerprint:
                    self._reply(
                        409,
                        {
                            "error": "Simulation setup mismatch",
                            "expected_fingerprint": setup_fingerprint,
                            "received_fingerprint": task["setup_fingerprint"],
                        },
                    )
                    return

                if register_task is None:
                    created, status = task_store.register(task)
                else:
                    created, status = register_task(task)

            except TaskConflictError as error:
                self._reply(409, {"error": str(error)})
                return

            except (ValueError, TimeoutError) as error:
                self._reply(400, {"error": str(error)})
                return

            self._reply(
                202 if created else 200,
                {
                    "task_id": task["task_id"],
                    "status": status,
                },
            )

    class WorkerHTTPServer(ThreadingHTTPServer):
        daemon_threads = True

        def service_actions(self) -> None:
            if on_tick is not None:
                on_tick()

    return WorkerHTTPServer((host, port), Handler)
