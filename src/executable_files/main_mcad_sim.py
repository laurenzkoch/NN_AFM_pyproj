from src.config.simulation_settings import SimulationSettings
from src.modules.application.simulation_run import run_simulation

DESIGN_COMBINATIONS: tuple[tuple[int, int], ...] = (
    # (1, 1)
    # (1, 10),
    # (1, 20),
    (1, 30),
    (1, 40),
    # (1, 50),
    # (1, 60),
    # (1, 70),
    # (1, 80),
    # (1, 90),
    (1, 100),
    (1, 200),
    (5, 5),
    (10, 3),
    (20, 3),
    # (1, 300),
    # (100, 1),
    # (200, 1),
    # (300, 1),
    # (100, 100),
    # (200, 200),
    # (300, 300),
)

SETTINGS: SimulationSettings = SimulationSettings(
    design_combinations=DESIGN_COMBINATIONS,
    worker_urls=(
        # "http://127.0.0.1:8001",
        # "http://10.152.132.71:8000",
    ),
    local_workers=4,
    generator_type="v2",
    start_eduvpn=False,
    heartbeat_interval_seconds=10.0,
)


def main() -> None:
    run_simulation(SETTINGS)


if __name__ == "__main__":
    main()
