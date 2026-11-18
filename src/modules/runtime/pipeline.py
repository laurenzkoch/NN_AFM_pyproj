from __future__ import annotations

import logging
import queue
from logging.handlers import QueueListener
from multiprocessing import Queue
from multiprocessing.queues import Queue as ProcessQueue
from threading import Lock, Thread
from time import perf_counter
from typing import Protocol

from src.config.config_logging import setup_main_logging
from src.modules.runtime.cancellation import (
    CancellationToken,
    PipelineCancelledError,
)
from src.modules.runtime.contracts import (
    PipelineUI,
    PipelineUIFactory,
)
from src.modules.runtime.events import EventType, PipelineEvent
from src.modules.runtime.processes.resources import determine_number_of_kernels
from src.modules.runtime.progress_timing import (
    ProgressTiming,
    format_duration,
)

logger = logging.getLogger(__name__)

REMAINING_TIME_UPDATE_INTERVAL_SECONDS: float = 1.0


class PipelineService(Protocol):
    def run(self) -> None: ...


class MyPipeline:
    def __init__(
        self,
        service_name: str,
        num_kernel: int = 1,
        ui_factory: PipelineUIFactory | None = None,
    ) -> None:
        self._used = False
        self._start_lock = Lock()
        self.cancellation: CancellationToken = CancellationToken()

        self.service_name: str = service_name

        self.max_progress_steps: int
        self.overall_max_value: int | None = None
        self.overall_value: int = 0
        self.num_workers: int = determine_number_of_kernels(num_kernel)

        self.progress_queue: ProcessQueue[PipelineEvent] = Queue()
        self.log_queue: ProcessQueue[logging.LogRecord] = Queue()
        self._queues_closed: bool = False
        self.queue_listener: QueueListener | None = None

        self.ui_factory: PipelineUIFactory | None = ui_factory
        self.ui: PipelineUI | None = None
        self._terminal_received = False
        self._terminal_event: EventType | None = None
        self._timing: ProgressTiming | None = None
        self._training_timing: ProgressTiming | None = None
        self._timing_total_steps: int | None = None
        self._last_ui_value = 0
        self._last_ui_text = "Ready"
        self._remaining_time_text_cache: str = "is calculated"
        self._next_remaining_time_update: float = 0.0

        self.service: PipelineService
        self.service_thread: Thread | None = None
        self.service_exception: BaseException | None = None

    def request_cancel(self) -> None:
        if self.cancellation.is_requested():
            return

        self.cancellation.request()
        logger.info("Cancellation requested for pipeline: %s", self.service_name)

    def _claim_run(self) -> None:
        with self._start_lock:
            if self._used:
                raise RuntimeError(
                    "This pipeline instance has already been used. "
                    "Create a new instance for another run."
                )

            self._used = True
            total = (
                self.max_progress_steps
                if self._timing_total_steps is None
                else self._timing_total_steps
            )
            self._timing = ProgressTiming(total)

    def _run_pipeline(self) -> None:
        root_logger = logging.getLogger()
        saved_handlers = list(root_logger.handlers)
        saved_level = root_logger.level
        original_error: BaseException | None = None

        try:
            self.queue_listener = setup_main_logging(self.log_queue)

            ui: PipelineUI = self._initialize_ui(title=self.service_name)
            self.ui = ui

            service_thread: Thread = self._initialize_service_thread()
            self.service_thread = service_thread

            service_thread.start()
            self._poll_queue()
            ui.run_ui()

        except BaseException as error:
            original_error = error
            self.request_cancel()
            raise

        finally:
            try:
                self._wait_for_thread(
                    raise_service_error=(original_error is None),
                )

                if original_error is not None and self.service_exception is not None:
                    original_error.add_note(
                        f"Service stopped with: {self.service_exception!r}"
                    )

            finally:
                try:
                    if self.ui is not None:
                        self.ui.destroy()
                finally:
                    try:
                        if self.queue_listener is not None:
                            self.queue_listener.stop()
                            for handler in self.queue_listener.handlers:
                                handler.close()
                    finally:
                        root_logger.handlers[:] = saved_handlers
                        root_logger.setLevel(saved_level)
                        self._close_queues()

    def _initialize_ui(self, title: str) -> PipelineUI:
        factory = self.ui_factory

        if factory is None:
            raise RuntimeError("No UI factory configured; pass ui_factory explicitly.")

        return factory(
            max_value=self.max_progress_steps,
            title=title,
            overall_max_value=self.overall_max_value,
            on_cancel=self.request_cancel,
        )

    def _initialize_service_thread(self) -> Thread:
        return Thread(
            target=self._run_service,
            daemon=False,
        )

    def _run_service(self) -> None:
        self.progress_queue.put(
            PipelineEvent(
                event_type=EventType.STARTED,
                text=f"{self.service_name} has been started",
            )
        )

        try:
            self.cancellation.raise_if_requested()
            self.service.run()
            self.cancellation.raise_if_requested()
        except PipelineCancelledError as exc:
            self.service_exception = exc
            logger.info("Pipeline cancelled: %s", self.service_name)
            self.progress_queue.put(
                PipelineEvent(
                    event_type=EventType.CANCELLED,
                    text=f"{self.service_name} cancelled",
                )
            )
        except BaseException as exc:
            self.service_exception = exc
            self.progress_queue.put(
                PipelineEvent(
                    event_type=EventType.FAILED,
                    text=f"{type(exc).__name__}: {exc}",
                )
            )
            logger.exception("Pipeline service failed: %s", self.service_name)
        else:
            self.progress_queue.put(
                PipelineEvent(
                    event_type=EventType.FINISHED,
                    text=f"{self.service_name} completed",
                )
            )

    def _wait_for_thread(
        self,
        *,
        raise_service_error: bool = True,
    ) -> None:
        thread = self.service_thread
        if thread is not None and thread.ident is not None:
            while thread.is_alive():
                thread.join(timeout=0.1)
                # Defensive drain if mainloop exits unexpectedly.
                for _ in range(1000):
                    try:
                        self.progress_queue.get_nowait()
                    except queue.Empty:
                        break
        if self.service_exception is not None and raise_service_error:
            raise self.service_exception

    def _queue_adapter(self, event: PipelineEvent) -> tuple[int, str, bool]:
        _value = 0
        _text = "default text"
        _true_if_done = False

        return _value, _text, _true_if_done

    def _get_remaining_time_text(
        self,
        timing: ProgressTiming,
    ) -> str:
        if self._terminal_event == EventType.CANCELLED:
            return "Aborted"

        if self._terminal_event == EventType.FAILED:
            return "Failed"

        if self._terminal_event == EventType.FINISHED:
            return "00:00:00"

        now: float = perf_counter()

        if now < self._next_remaining_time_update:
            return self._remaining_time_text_cache

        self._next_remaining_time_update = now + REMAINING_TIME_UPDATE_INTERVAL_SECONDS

        training_timing = self._training_timing

        if training_timing is not None:
            if training_timing.completed_units == training_timing.total_units:
                remaining = "Final phase underway"

            else:
                estimate = training_timing.remaining_seconds

                remaining = (
                    "is calculated (finales Training)"
                    if estimate is None
                    else (f"{format_duration(estimate)} (finales Training)")
                )

        elif timing.completed_units == timing.total_units:
            remaining = "Final phase underway"

        else:
            estimate = timing.remaining_seconds

            remaining = (
                "is calculated" if estimate is None else format_duration(estimate)
            )

        self._remaining_time_text_cache = remaining

        return remaining

    def _poll_queue(self) -> None:
        ui = self.ui
        thread = self.service_thread

        if ui is None or thread is None:
            raise RuntimeError("GUI und Servicethread are not initialized.")

        saw_empty = False

        for _ in range(100):
            try:
                event = self.progress_queue.get_nowait()

            except queue.Empty:
                saw_empty = True
                break

            if (
                event.event_type == EventType.STARTED
                and event.outcome == "final_training_started"
            ):
                if event.max_steps is None:
                    raise ValueError("Final training requires a channel count.")

                self._training_timing = ProgressTiming(event.max_steps)

            if (
                event.event_type == EventType.PROGRESS
                and event.outcome == "final_training_channel_completed"
            ):
                training_timing = self._training_timing

                if training_timing is None:
                    raise RuntimeError("Final training timing was not started.")

                training_timing.advance(event.increment)

                value, text, terminal = (
                    self._last_ui_value,
                    event.text,
                    False,
                )

            else:
                value, text, terminal = self._queue_adapter(event)

            self._last_ui_value = value
            self._last_ui_text = text

            timing = self._timing

            if (
                timing is not None and event.event_type == EventType.PROGRESS
            ) and event.outcome in (
                "simulated",
                "dropped",
                "existing",
                "copied",
                "trial_completed",
                "training_channel_completed",
                "trials_restored",
            ):
                timing.advance(
                    event.increment,
                    credited=event.outcome
                    in (
                        "dropped",
                        "existing",
                        "copied",
                        "trials_restored",
                    ),
                )

            if terminal:
                self._terminal_event = event.event_type

                if self._training_timing is not None:
                    self._training_timing.stop()

                if timing is not None:
                    timing.stop()

            self._terminal_received = self._terminal_received or terminal

        if not ui.close_requested:
            text = self._last_ui_text
            timing = self._timing

            if timing is not None:
                remaining = self._get_remaining_time_text(timing)

                text += (
                    "\nDuration: "
                    f"{format_duration(timing.elapsed_seconds)}"
                    "\nEstimated time remaining: "
                    f"{remaining}"
                )

            ui.update_ui(
                text=text,
                _value=self._last_ui_value,
                max_steps=self.max_progress_steps,
                overall_value=self.overall_value,
            )

        if self._terminal_received and not thread.is_alive() and saw_empty:
            ui.mark_finished()
            return

        ui.schedule(100, self._poll_queue)

    def _close_queues(self) -> None:
        if self._queues_closed:
            return

        self.progress_queue.cancel_join_thread()
        self.progress_queue.close()

        self.log_queue.close()
        self.log_queue.join_thread()

        self._queues_closed = True
