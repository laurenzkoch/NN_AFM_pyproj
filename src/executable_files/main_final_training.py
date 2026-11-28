from src.modules.runtime.processes.cpu_threads import configure_numeric_threads

MODEL_FOLDER: str = "Reference_model/<Optimierungslauf>"
WORKERS: int = 4
NATIVE_THREADS_PER_PROCESS: int = 1


def main() -> None:
    configure_numeric_threads(NATIVE_THREADS_PER_PROCESS)

    import torch

    from src.modules.application.final_training_run import run_saved_final_training

    torch.set_num_threads(NATIVE_THREADS_PER_PROCESS)
    run_saved_final_training(MODEL_FOLDER, WORKERS)


if __name__ == "__main__":
    main()
