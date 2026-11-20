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
    "Reference_model_pointwise/20261118_194538_1673f421/RawModel.json"
)

TRAINING_CSVS: tuple[str, ...] = (
    # "Results_EMagnetic_simulation_1_30_5_GenType-v2_11.11.2026_23-55-10_CET_5525c575.csv",
    "Results_EMagnetic_simulation_1_200_5_GenType-v2_13.11.2026_19-30-06_CET_eb3e05e3.csv",
)

SETTINGS: RawTrainingSettings = RawTrainingSettings(
    raw_model=RAW_MODEL_PATH,
    training_csvs=TRAINING_CSVS,
    seed=42,
    create_reports=True,
    training=TrainingSettings(
        learning_rate=1e-3,
        weight_decay=0,
        num_epochs=2000,
        patience=50,
        # loss_function="relative_squared",  # mse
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
