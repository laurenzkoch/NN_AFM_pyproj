from pathlib import Path

from src.config.config_logging import configure_application_logging
from src.modules.application.csv_audit_run import run_csv_audit

CSV_FOLDER: Path = Path(r"D:\Python_Projects\NN_AFM_pyproj\data\MCAD_Results\final")
REFERENCE_CSV: str | None = None

# Path(r"D:\Python_Projects\NN_AFM_pyproj\data\MCAD_Results\final")


def main() -> None:
    configure_application_logging()
    output = run_csv_audit(CSV_FOLDER, REFERENCE_CSV)
    print(f"Prüfbericht: {output}")


if __name__ == "__main__":
    main()
