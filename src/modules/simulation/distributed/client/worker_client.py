"""HTTP client for a simulation worker."""

import json
import math
from contextlib import closing
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import quote, urlsplit

from src.modules.simulation.distributed.contracts import (
    SimulationTask,
    parse_run_id,
    parse_simulation_task,
)


class WorkerClientError(RuntimeError):
    pass


class WorkerConnectionError(WorkerClientError):
    pass


class WorkerHTTPError(WorkerClientError):
    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        super().__init__(f"Worker returned HTTP {status_code}: {detail}")


class WorkerClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        timeout_seconds: float = 10.0,
    ) -> None:
        url = urlsplit(base_url)
        hostname: str | None = url.hostname

        if (
            url.scheme not in ("http", "https")
            or not hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Use an HTTP(S) worker URL without credentials or query.")

        if len(token) < 32:
            raise ValueError("The worker token must contain at least 32 characters.")

        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("The HTTP timeout must be finite and positive.")

        self.base_url = url.geturl().rstrip("/")
        self._host: str = hostname
        self._port = url.port
        self._secure = url.scheme == "https"
        self._prefix = url.path.rstrip("/")
        self._token = token
        self.timeout_seconds = timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        payload: SimulationTask | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, object]:
        body = (
            None
            if payload is None
            else json.dumps(
                payload,
                allow_nan=False,
            ).encode("utf-8")
        )

        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

        connection_type = HTTPSConnection if self._secure else HTTPConnection

        try:
            with closing(
                connection_type(
                    self._host,
                    self._port,
                    timeout=(
                        self.timeout_seconds
                        if timeout_seconds is None
                        else timeout_seconds
                    ),
                )
            ) as connection:
                connection.request(
                    method,
                    self._prefix + path,
                    body,
                    headers,
                )

                response = connection.getresponse()
                status_code = response.status
                raw = response.read(8 * 1024 * 1024 + 1)

        except (OSError, HTTPException) as error:
            raise WorkerConnectionError(
                f"Cannot communicate with worker {self._host}:{self._port}: {error}"
            ) from error

        if len(raw) > 8 * 1024 * 1024:
            raise WorkerClientError("The worker response exceeds 8 MiB.")

        if status_code not in (200, 202):
            raise WorkerHTTPError(
                status_code,
                raw.decode("utf-8", errors="replace")[:500],
            )

        try:
            result = json.loads(raw)
        except ValueError as error:
            raise WorkerClientError("The worker returned invalid JSON.") from error

        if not isinstance(result, dict):
            raise WorkerClientError("The worker response must be a JSON object.")

        return result

    def health(
        self,
        expected_fingerprint: str,
    ) -> dict[str, object]:
        result = self._request("GET", "/health")

        if result.get("service") != "NN_AFM" or result.get("status") != "ok":
            raise WorkerClientError("Unexpected worker health response.")

        if result.get("setup_fingerprint") != expected_fingerprint:
            raise WorkerClientError("The worker has a different simulation setup.")

        if type(result.get("execution_enabled")) is not bool:
            raise WorkerClientError("The worker execution status is invalid.")

        return result

    @staticmethod
    def _check_task(
        result: dict[str, object],
        task_id: str,
    ) -> dict[str, object]:
        if result.get("task_id") != task_id:
            raise WorkerClientError("The worker returned a different task ID.")

        if result.get("status") not in (
            "queued",
            "running",
            "completed",
            "rejected",
            "failed",
            "cancelled",
        ):
            raise WorkerClientError("The worker returned an invalid task status.")

        return result

    def submit(
        self,
        task: SimulationTask,
    ) -> dict[str, object]:
        validated = parse_simulation_task(task)
        result = self._request("POST", "/tasks", validated)

        return self._check_task(
            result,
            validated["task_id"],
        )

    def renew_run(self, run_id: str) -> float:
        run_id = parse_run_id(run_id)

        result = self._request(
            "POST",
            f"/runs/{run_id}/heartbeat",
        )
        timeout = result.get("timeout_seconds")

        if (
            result.get("run_id") != run_id
            or result.get("status") != "active"
            or isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
        ):
            raise WorkerClientError("Invalid controller heartbeat acknowledgement.")

        if not math.isfinite(timeout) or timeout <= 0:
            raise WorkerClientError("Invalid controller heartbeat timeout.")

        return float(timeout)

    def finish_run(self, run_id: str) -> None:
        run_id = parse_run_id(run_id)
        result = self._request(
            "POST",
            f"/runs/{run_id}/finish",
            timeout_seconds=max(self.timeout_seconds, 60.0),
        )
        if result.get("run_id") != run_id or result.get("status") != "finished":
            raise WorkerClientError("The worker did not confirm run completion.")

    def cancel_run(self, run_id: str) -> dict[str, object]:
        run_id = parse_run_id(run_id)

        result = self._request(
            "POST",
            f"/runs/{run_id}/cancel",
        )

        if (
            result.get("run_id") != run_id
            or result.get("status") != "cancelled"
            or type(result.get("restart_required")) is not bool
        ):
            raise WorkerClientError("The worker did not confirm run cancellation.")

        return result

    def acknowledge_task(self, run_id: str, task_id: str) -> None:
        run_id = parse_run_id(run_id)
        if not task_id.strip():
            raise ValueError("A task ID is required.")

        result = self._request(
            "POST",
            f"/runs/{run_id}/tasks/{quote(task_id, safe='')}/ack",
        )
        if (
            result.get("run_id") != run_id
            or result.get("task_id") != task_id
            or result.get("acknowledged") is not True
        ):
            raise WorkerClientError(
                "The worker did not confirm result acknowledgement."
            )

    def get_task(self, task_id: str) -> dict[str, object]:
        if not task_id.strip():
            raise ValueError("A task ID is required.")

        result = self._request(
            "GET",
            "/tasks/" + quote(task_id, safe=""),
        )

        return self._check_task(result, task_id)
