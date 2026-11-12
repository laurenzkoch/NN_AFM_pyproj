import logging
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path

import pytest

from src.modules.process.motor_cad_processes import (
    mcad_instance_handling as instances,
)
from src.modules.runtime.events import PipelineEvent


def test_instance_restarts_after_125_load_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_queues: tuple[
        ProcessQueue[PipelineEvent],
        ProcessQueue[logging.LogRecord],
    ],
) -> None:
    _, log_queue = event_queues
    actions: list[str] = []

    monkeypatch.setattr(
        instances, "_completed_load_points", 0
    )
    monkeypatch.setattr(
        instances, "_restart_log_queue", log_queue
    )
    monkeypatch.setattr(
        instances, "_restart_temp_root", tmp_path
    )

    def close(*, raise_on_error: bool = False) -> None:
        assert raise_on_error
        actions.append("close")

    def initialize(
        queue: ProcessQueue[logging.LogRecord],
        temp_root: Path | None = None,
    ) -> None:
        assert queue is log_queue
        assert temp_root == tmp_path

        actions.append("initialize")
        monkeypatch.setattr(
            instances, "_completed_load_points", 0
        )

    monkeypatch.setattr(
        instances, "shutdown_mcad_instance", close
    )
    monkeypatch.setattr(
        instances, "init_mcad_instance", initialize
    )

    for _ in range(2):
        previous_actions = len(actions)

        for _ in range(125):
            instances.prepare_mcad_instance()
            instances.record_mcad_load_point()

        assert len(actions) == previous_actions

        instances.prepare_mcad_instance()

        assert actions[previous_actions:] == [
            "close",
            "initialize",
        ]
        assert instances._completed_load_points == 0