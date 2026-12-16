from src.config.simulation_settings import SimulationSettings
from src.modules.application.simulation_run import run_simulation

DESIGN_COMBINATIONS: tuple[tuple[int, int], ...] = (
    # (1, 30), #training CNN
    # (1, 40), #training
    # (1, 100), #test
    # (1, 200), #training
    # (5, 5), #training
    # (10, 3), #test
    # (20, 3), #training
    # (3, 5), # training CNN #Results_EMagnetic_simulation_3_5_5_GenType-v2_08.12.2026_11-28-49_CET_cb4677ae.csv
    # (1, 10), # test #Results_EMagnetic_simulation_1_10_5_GenType-v2_08.12.2026_16-46-41_CET_a52dc3c2.csv
    # (4, 4), #test #Results_EMagnetic_simulation_4_4_5_GenType-v2_08.12.2026_17-43-32_CET_8c46c8a1.csv
    (
        15,
        3,
    ),  # training CNN #Results_EMagnetic_simulation_15_3_5_GenType-v2_08.12.2026_13-42-00_CET_cd6120d0.csv
)

SETTINGS: SimulationSettings = SimulationSettings(
    design_combinations=DESIGN_COMBINATIONS,
    worker_urls=(
        # "http://127.0.0.1:8001",
        # "http://10.152.132.71:8000",
    ),
    csv_paths=(
        "Results_EMagnetic_simulation_15_3_5_GenType-v2_08.12.2026_13-42-00_CET_cd6120d0.csv",
    ),
    local_workers=5,
    generator_type="v2",
    start_eduvpn=False,
    heartbeat_interval_seconds=10.0,
)


def main() -> None:
    run_simulation(SETTINGS)


if __name__ == "__main__":
    main()
