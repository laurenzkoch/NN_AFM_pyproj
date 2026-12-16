from pathlib import Path

from src.config.training_settings import CombiLossGrid
from src.modules.runtime.processes.cpu_threads import configure_numeric_threads

MODEL_FOLDER: str = "Combi_model/20261211_193010_587521c0"
COMBI_LOSS_GRID: CombiLossGrid | None = "full_map"
RAW_MODEL_PATH: Path | None = Path(
    "Combi_model/20261211_193010_587521c0/RawModel.pt"
)
WORKERS: int = 6
NATIVE_THREADS_PER_PROCESS: int = 1


def main() -> None:
    configure_numeric_threads(NATIVE_THREADS_PER_PROCESS)

    import torch

    from src.modules.application.final_training_run import run_saved_final_training

    torch.set_num_threads(NATIVE_THREADS_PER_PROCESS)
    run_saved_final_training(
        MODEL_FOLDER,
        WORKERS,
        combi_loss_grid=COMBI_LOSS_GRID,
        raw_model_path=RAW_MODEL_PATH,
    )


if __name__ == "__main__":
    main()
