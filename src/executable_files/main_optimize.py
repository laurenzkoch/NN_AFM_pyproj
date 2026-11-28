from src.config.optimization_settings import (
    OptimizationSettings,
)
from src.config.training_settings import TrainingSettings
from src.modules.runtime.processes.cpu_threads import configure_numeric_threads

NATIVE_THREADS_PER_PROCESS: int = 1

SETTINGS: OptimizationSettings = OptimizationSettings(
    training_csvs=(
        "Results_EMagnetic_simulation_1_200_5_GenType-v2_13.11.2026_19-30-06_CET_eb3e05e3.csv",
        # "Results_EMagnetic_simulation_1_30_5_GenType-v2_11.11.2026_23-55-10_CET_5525c575.csv",
        # "Results_EMagnetic_simulation_1_100_5_GenType-v2_06.11.2026_19-30-03_CET_3aede4ab.csv",
    ),
    network_type="MLP",
    point_batch_size=None,#1024,
    trials_per_worker=100,
    workers=4,
    max_layers=3,
    max_neurons=300,
    unit_step=5,
    min_latent_dim=1,
    max_latent_dim=50,
    latent_step=1,
    seed=42,
    worker_timeout_seconds=None,
    autoencoders=None,  # Path(
    # r"D:\Python_Projects\NN_AFM_pyproj\data\trained_nn"
    # r"\AutoencoderCollections\20261121_123145_96c0be6c"
    # r"\AutoencoderCollection.pt"
    # ),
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

    import torch

    torch.set_num_threads(NATIVE_THREADS_PER_PROCESS)

    from src.modules.application.optimization_run import run_optimization

    run_optimization(SETTINGS)


if __name__ == "__main__":
    main()
