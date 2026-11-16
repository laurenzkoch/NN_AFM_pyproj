from pathlib import Path

from src.config.training_settings import (
    RawTrainingSettings,
    TrainingSettings,
)
from src.modules.runtime.processes.cpu_threads import (
    configure_numeric_threads,
)

NATIVE_THREADS_PER_PROCESS: int = 1

RAW_MODEL_PATH: Path | None = None  # Path(
# "data/trained_nn/Combi_model/DEINE_LAUFKENNUNG/RawModel.json"
# )

TRAINING_CSVS: tuple[str, ...] = (
    "training_01.csv",
    "training_02.csv",
)

SETTINGS: RawTrainingSettings = RawTrainingSettings(
    raw_model=RAW_MODEL_PATH,
    training_csvs=TRAINING_CSVS,
    seed=42,
    create_reports=True,
    training=TrainingSettings(
        learning_rate=1e-3,
        weight_decay=0.0,
        num_epochs=2000,
        patience=50,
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
