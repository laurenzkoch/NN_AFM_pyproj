from src.modules.neuronal_networks.model_data_io.model_paths import (
    resolve_model_directory,
)
from src.modules.plotting.prediction_report import create_prediction_report
from src.modules.plotting.prediction_results import plot_prediction_results
from src.modules.plotting.training_data_analysis_run import (
    replot_training_data_analysis,
)
from src.modules.plotting.training_size_report_run import (
    find_training_size_directories,
    replot_training_size_report,
)

MODEL_FOLDER: str = "Reference_model_pointwise/20261127_172839_697dbab8"#20261128_114604_2f962420"#/0020_machines"
PLOT_PREDICTIONS: bool = True
PLOT_TRAINING_DATA: bool = False
PLOT_TRAINING_SIZE_REPORT: bool = True


def main() -> None:
    directory = resolve_model_directory(MODEL_FOLDER)

    if PLOT_TRAINING_SIZE_REPORT:
        replot_training_size_report(directory)

    if PLOT_PREDICTIONS or PLOT_TRAINING_DATA:
        runs = find_training_size_directories(directory)
        model_directory = runs[-1][1] if runs else directory

        if PLOT_PREDICTIONS:
            plot_prediction_results(model_directory)
            create_prediction_report(model_directory)

        if PLOT_TRAINING_DATA:
            replot_training_data_analysis(model_directory)


if __name__ == "__main__":
    main()
