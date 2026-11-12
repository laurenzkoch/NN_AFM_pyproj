from pathlib import Path

import pytest

from src.modules.simulation.execution.contracts import SimulationExecutor
from src.modules.simulation.sim_pipeline import SimulationPipeline


def test_network_capacity_is_independent_of_main_cpu_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.modules.process.resources.os.cpu_count",
        lambda: 1,
    )

    def create_executor() -> SimulationExecutor:
        raise AssertionError(
            "The constructor must not start an executor."
        )

    pipeline = SimulationPipeline(
        design_combinations=[(1, 1)],
        start_eduvpn=False,
        gen_type="v2",
        csv_paths=[tmp_path / "result.csv"],
        num_workers=8,
        executor_factory=create_executor,
    )

    try:
        assert pipeline.num_workers == 8
        assert pipeline.service.num_workers == 8
        assert pipeline.service.executor_factory is create_executor
    finally:
        pipeline._close_queues()