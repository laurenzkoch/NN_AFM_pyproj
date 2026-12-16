from pathlib import Path

from src.config.training_settings import (
    RawTrainingSettings,
    TrainingSettings,
)
from src.modules.runtime.processes.cpu_threads import (
    configure_numeric_threads,
)

NATIVE_THREADS_PER_PROCESS: int = 1

RAW_MODEL_PATH: Path | None = Path(
    "Combi_model/20261211_193010_587521c0/RawModel.pt"
)

SETTINGS: RawTrainingSettings = RawTrainingSettings(
    raw_model=RAW_MODEL_PATH,
    training_csvs=(
        "Results_EMagnetic_simulation_1_200_5_GenType-v2_13.11.2026_19-30-06_CET_eb3e05e3.csv",
        "Results_EMagnetic_simulation_5_5_5_GenType-v2_30.11.2026_11-31-28_CET_12852830.csv",
        "Results_EMagnetic_simulation_1_40_5_GenType-v2_19.11.2026_17-30-43_CET_cc9431ec.csv",
        "Results_EMagnetic_simulation_20_3_5_GenType-v2_05.12.2026_15-45-34_CET_1be822ff.csv",
        # "Results_EMagnetic_simulation_1_30_5_GenType-v2_19.11.2026_17-30-43_CET_cc9431ec.csv",
        # "Results_EMagnetic_simulation_3_5_5_GenType-v2_08.12.2026_11-28-49_CET_cb4677ae.csv",
        # "Results_EMagnetic_simulation_15_3_5_GenType-v2_08.12.2026_13-42-00_CET_cd6120d0.csv",
    ),
    test_csvs=(
        "Results_EMagnetic_simulation_1_100_5_GenType-v2_19.11.2026_17-30-43_CET_cc9431ec.csv",
        "Results_EMagnetic_simulation_10_3_5_GenType-v2_03.12.2026_00-04-17_CET_c2503805.csv",
        "Results_EMagnetic_simulation_4_4_5_GenType-v2_08.12.2026_17-43-32_CET_8c46c8a1.csv",
        "Results_EMagnetic_simulation_1_10_5_GenType-v2_08.12.2026_16-46-41_CET_a52dc3c2.csv",
    ),
    seed=42,
    create_reports=True,
    training=TrainingSettings(
        learning_rate=1e-3,
        weight_decay=0,
        num_epochs=4000,
        patience=50,
        combi_loss_grid="full_map",
    ),
)


def main() -> None:
    configure_numeric_threads(NATIVE_THREADS_PER_PROCESS)

    from src.modules.application.training_run import (
        run_training,
    )

    run_training(SETTINGS)


if __name__ == "__main__":
    main()
