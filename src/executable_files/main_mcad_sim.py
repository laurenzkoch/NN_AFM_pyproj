from src.config.simulation_settings import SimulationSettings
from src.modules.application.simulation_run import run_simulation

DESIGN_COMBINATIONS: tuple[tuple[int, int], ...] = (
    #(1, 30), #training CNN
    #(1, 40), #training
    #(1, 100), #test
    #(1, 200), #training
    #(5, 5), #training
    #(10, 3), #test
    (20, 3), #training
    #(3, 3), #test
    #(3, 5), # training CNN
    #(15, 3), #training CNN
)

SETTINGS: SimulationSettings = SimulationSettings(
    design_combinations=DESIGN_COMBINATIONS,
    worker_urls=(
        # "http://127.0.0.1:8001",
        # "http://10.152.132.71:8000",
    ),
    csv_paths=(
        "Results_EMagnetic_simulation_20_3_5_GenType-v2_05.12.2026_15-45-34_CET_1be822ff.csv",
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
