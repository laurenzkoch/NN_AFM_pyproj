"""Scalar training diagnostics with bounded progress logging."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import TypedDict

from src.config.training_settings import LossFunction
from src.modules.runtime.cancellation import PipelineCancelledError

logger = logging.getLogger(__name__)

PROGRESS_LOG_INTERVAL_SECONDS: float = 10.0


class TrainingDetails(TypedDict):
    model_name: str
    parameter_count: int
    parameter_bytes: int
    train_shape: tuple[int, ...]
    validation_shape: tuple[int, ...]
    max_epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    fixed_autoencoder: bool
    loss_function: LossFunction
    relative_min_denominator: float | None


@dataclass(slots=True)
class TrainingMonitor:
    details: TrainingDetails
    started_at: float
    clock: Callable[[], float] = perf_counter

    completed_epochs: int = field(default=0, init=False)
    stopped_early: bool = field(default=False, init=False)
    _last_report_at: float = field(init=False)

    def __post_init__(self) -> None:
        self._last_report_at = self.started_at
        logger.info("Training started: %s", self.details)

    def report_epoch(
        self,
        epoch: int,
        training_loss: float,
        validation_loss: float,
        best_validation_loss: float,
        stopped_early: bool,
    ) -> None:
        self.completed_epochs = epoch
        self.stopped_early = stopped_early

        now: float = self.clock()

        if (
            epoch != 1
            and epoch != self.details["max_epochs"]
            and not stopped_early
            and now - self._last_report_at < PROGRESS_LOG_INTERVAL_SECONDS
        ):
            return

        logger.debug(
            "Training progress: model=%s epoch=%d/%d train_loss=%.9g "
            "validation_loss=%.9g best_validation_loss=%.9g elapsed_s=%.3f",
            self.details["model_name"],
            epoch,
            self.details["max_epochs"],
            training_loss,
            validation_loss,
            best_validation_loss,
            now - self.started_at,
        )

        self._last_report_at = now

    def finished(
        self,
        best_validation_loss: float,
        duration: float,
    ) -> None:
        logger.info(
            "Training finished: model=%s epochs=%d/%d reason=%s "
            "best_validation_loss=%.9g elapsed_s=%.3f",
            self.details["model_name"],
            self.completed_epochs,
            self.details["max_epochs"],
            "early_stopping" if self.stopped_early else "epoch_limit",
            best_validation_loss,
            duration,
        )

    def interrupted(self, error: BaseException) -> None:
        message: str = (
            "Training interrupted: model=%s completed_epochs=%d "
            "elapsed_s=%.3f error_type=%s"
        )

        arguments: tuple[object, ...] = (
            self.details["model_name"],
            self.completed_epochs,
            self.clock() - self.started_at,
            type(error).__name__,
        )

        if isinstance(error, PipelineCancelledError):
            logger.info(message, *arguments)
        else:
            logger.exception(message, *arguments)
