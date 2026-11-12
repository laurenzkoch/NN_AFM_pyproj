"""Keep a controller run alive and close its worker processes at exit."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from threading import Event, Lock, Thread
from time import monotonic
from types import TracebackType

from src.modules.simulation.distributed.contracts import parse_run_id
from src.modules.simulation.distributed.worker_client import (
    WorkerClient,
    WorkerClientError,
    WorkerConnectionError,
)

logger = logging.getLogger(__name__)


class NetworkRunSession:
    def __init__(
            self,
            clients: list[WorkerClient],
            run_id: str,
            *,
            on_failure: Callable[[], None],
            is_cancelled: Callable[[], bool],
            interval_seconds: float = 10.0,
            clock: Callable[[], float] = monotonic,
    ) -> None:
        if not clients:
            raise ValueError("Configure at least one worker.")

        if (
                isinstance(interval_seconds, bool)
                or not math.isfinite(interval_seconds)
                or interval_seconds <= 0
        ):
            raise ValueError(
                "interval_seconds must be finite and positive."
            )

        self._clients = tuple(clients)
        self.run_id = parse_run_id(run_id)
        self._on_failure = on_failure
        self._is_cancelled = is_cancelled
        self._interval = interval_seconds
        self._clock = clock

        self._stop = Event()
        self._state_lock = Lock()
        self._thread: Thread | None = None
        self._closed = False
        self._failure: WorkerClientError | None = None

        self._started: list[WorkerClient] = []
        self._last_success: dict[WorkerClient, float] = {}
        self._timeouts: dict[WorkerClient, float] = {}
        self._disconnected: set[WorkerClient] = set()

    def __enter__(self) -> NetworkRunSession:
        if self._closed or self._started:
            raise RuntimeError(
                "The network session cannot be reused."
            )

        try:
            for client in self._clients:
                self._started.append(client)

                sent_at = self._clock()
                timeout = client.renew_run(self.run_id)
                self._validate_timeout(timeout)

                self._last_success[client] = sent_at
                self._timeouts[client] = timeout

                logger.info(
                    "Controller lease acquired: "
                    "run_id=%s worker=%s timeout_s=%.1f",
                    self.run_id,
                    client.base_url,
                    timeout,
                )

            self._thread = Thread(
                target=self._run,
                name="controller-heartbeat",
                daemon=True,
            )
            self._thread.start()

        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(
                    "Network session cleanup failed: "
                    f"{cleanup_error}"
                )
                logger.exception(
                    "Network session startup cleanup failed"
                )
            raise

        return self

    def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
    ) -> None:
        try:
            self.close()

        except Exception as cleanup_error:
            if exc is None:
                raise

            exc.add_note(
                f"Network session cleanup failed: {cleanup_error}"
            )
            logger.exception(
                "Network session cleanup failed"
            )

    def _validate_timeout(self, timeout: float) -> None:
        if self._interval * 3 >= timeout:
            raise WorkerClientError(
                "The heartbeat interval must be less than "
                "one third of the worker timeout."
            )

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            if not self._pulse():
                return

    def _pulse(self) -> bool:
        for client in self._started:
            if self._stop.is_set() or self._is_cancelled():
                return False

            sent_at = self._clock()

            try:
                timeout = client.renew_run(self.run_id)
                self._validate_timeout(timeout)

            except WorkerConnectionError as error:
                if self._stop.is_set() or self._is_cancelled():
                    return False

                elapsed = (
                        self._clock()
                        - self._last_success[client]
                )

                if elapsed >= self._timeouts[client]:
                    self._fail(client, error)
                    return False

                if client not in self._disconnected:
                    logger.warning(
                        "Controller heartbeat interrupted: "
                        "run_id=%s worker=%s detail=%s",
                        self.run_id,
                        client.base_url,
                        error,
                    )
                    self._disconnected.add(client)

            except Exception as error:
                if self._stop.is_set() or self._is_cancelled():
                    return False

                self._fail(client, error)
                return False

            else:
                self._last_success[client] = sent_at
                self._timeouts[client] = timeout

                if client in self._disconnected:
                    self._disconnected.remove(client)
                    logger.info(
                        "Controller heartbeat restored: "
                        "run_id=%s worker=%s",
                        self.run_id,
                        client.base_url,
                    )

                logger.debug(
                    "Controller heartbeat renewed: "
                    "run_id=%s worker=%s",
                    self.run_id,
                    client.base_url,
                )

        return True

    def _fail(
            self,
            client: WorkerClient,
            error: Exception,
    ) -> None:
        with self._state_lock:
            self._failure = WorkerClientError(
                "Controller heartbeat failed: "
                f"worker={client.base_url}; {error}"
            )

        self._stop.set()

        logger.error(
            "Controller heartbeat failed: "
            "run_id=%s worker=%s detail=%s",
            self.run_id,
            client.base_url,
            error,
        )

        try:
            self._on_failure()
        except Exception:
            logger.exception(
                "Heartbeat cancellation callback failed"
            )

    def raise_if_failed(self) -> None:
        with self._state_lock:
            failure = self._failure

        if failure is not None:
            raise failure

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._stop.set()

        thread = self._thread
        if thread is not None and thread.ident is not None:
            thread.join()

        failures: list[str] = []

        for client in self._started:
            try:
                client.cancel_run(self.run_id)

            except Exception as error:
                failures.append(
                    f"{client.base_url}: {error}"
                )
                logger.exception(
                    "Network run cleanup failed: "
                    "run_id=%s worker=%s",
                    self.run_id,
                    client.base_url,
                )

            else:
                logger.info(
                    "Network run cleanup confirmed: "
                    "run_id=%s worker=%s",
                    self.run_id,
                    client.base_url,
                )

        if failures:
            raise WorkerClientError(
                "Network run cleanup was not confirmed "
                "by every worker: "
                + "; ".join(failures)
            )
