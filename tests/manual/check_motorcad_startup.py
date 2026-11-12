"""Check local Motor-CAD startup and model loading."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.config.config_logging import configure_application_logging
from src.modules.process.motor_cad_processes.mcad_instance_handling import (
    open_mcad_file,
)
from src.modules.process.motor_cad_processes.mcad_processing import (
    MCADProcessor,
)


def main() -> None:
    configure_application_logging()

    with TemporaryDirectory(
        prefix="NN_AFM_worker_check_"
    ) as directory:
        with MCADProcessor() as mcad:
            open_mcad_file(mcad, temp_root=Path(directory))

            for name in ("Pole_Number", "Slot_Number", "Stator_Bore"):
                print(
                    f"{name}: {mcad.get_value_from_mcad(name)}",
                    flush=True,
                )

    print(
        "Motor-CAD startup, model loading and cleanup completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()