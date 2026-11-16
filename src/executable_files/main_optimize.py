from src.config.optimization_settings import (
    OptimizationSettings,
)
from src.config.training_settings import TrainingSettings
from src.modules.runtime.processes.cpu_threads import configure_numeric_threads

NATIVE_THREADS_PER_PROCESS: int = 1

SETTINGS: OptimizationSettings = OptimizationSettings(
    training_csvs=("Results_EMagnetic_simulation_1_200_5_GenType-v2_13.11.2026_19-30-06_CET_eb3e05e3.csv",),
    network_type="MLP",
    trials_per_worker=50,
    workers=4,
    max_layers=3,
    max_neurons=300,
    unit_step=10,
    min_latent_dim=1,
    max_latent_dim=50,
    latent_step=1,
    seed=42,
    worker_timeout_seconds=None,
    autoencoders=None,
    resume_studies=(),
    training=TrainingSettings(
        learning_rate=1e-3,
        weight_decay=0,
        num_epochs=2000,
        patience=50,
    ),
)


def main() -> None:
    configure_numeric_threads(NATIVE_THREADS_PER_PROCESS)

    from src.modules.application.optimization_run import run_optimization

    run_optimization(SETTINGS)


if __name__ == "__main__":
    main()
