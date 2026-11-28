"""Plot test accuracy and training effort against the training-set size."""

import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.application.final_training_export import TrainingSizeResult
from src.modules.neuronal_networks.models.variants import (
    ModelVariant,
    model_display_name,
)
from src.modules.plotting.fonts import require_arial
from src.modules.plotting.prediction_base import (
    CHANNEL_LABELS,
    DATASET_STYLES,
    PREDICTION_STYLE,
)


def create_training_size_report(
    directory: Path,
    variant: ModelVariant,
    runs: Sequence[TrainingSizeResult],
) -> Path:
    require_arial()
    if not runs:
        raise ValueError("Training-size report requires completed training runs.")

    counts = [run.machine_count for run in runs]
    test_color = next(
        style.color for style in DATASET_STYLES if style.split_name == "test"
    )
    train_color = next(
        style.color for style in DATASET_STYLES if style.split_name == "train"
    )
    output = directory / f"training_size_report_{variant}.pdf"

    with NamedTemporaryFile(dir=directory, suffix=".pdf", delete=False) as stream:
        temporary = Path(stream.name)

    try:
        with (
            mpl.rc_context(rc=PREDICTION_STYLE),
            PdfPages(
                temporary, metadata={"Title": "Einfluss der Trainingsdatenmenge"}
            ) as pdf,
        ):
            for index, channel_name in enumerate(OUTPUT_NEURON_LIST):
                label, _ = CHANNEL_LABELS[channel_name]
                statistics = [run.channels[index] for run in runs]
                values = [run.test_r2[index] for run in runs]
                test_r2 = [math.nan if value is None else value for value in values]
                train_values = [run.train_r2[index] for run in runs]
                train_r2 = [
                    math.nan if value is None else value for value in train_values
                ]

                threshold = 0.9
                first_above = min(
                    (
                        (count, score)
                        for count, score in zip(counts, test_r2, strict=True)
                        if math.isfinite(score) and score > threshold
                    ),
                    default=None,
                )

                fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4), layout="constrained")
                try:
                    fig.suptitle(f"{model_display_name(variant)} · {label}")
                    accuracy_ax = fig.add_subplot()
                    accuracy_ax.plot(
                        counts,
                        train_r2,
                        color=train_color,
                        marker=".",
                        label="Training",
                    )
                    accuracy_ax.plot(
                        counts, test_r2, color=test_color, marker=".", label="Test"
                    )
                    accuracy_ax.set_ylabel("R²")
                    accuracy_ax.axhline(
                        y=threshold,
                        color="0.35",
                        linestyle="--",
                        linewidth=1.0,
                        label="R² = 0,9",
                    )

                    if first_above is not None:
                        count, score = first_above
                        accuracy_ax.vlines(
                            count,
                            threshold,
                            score,
                            color=test_color,
                            linewidth=1.0,
                        )
                        accuracy_ax.scatter(
                            count,
                            score,
                            s=90,
                            facecolors="white",
                            edgecolors=test_color,
                            linewidths=2.0,
                            zorder=3,
                            label=f"Test erstmals über 0,9 bei {count} Trainingsmaschinen",
                        )

                    accuracy_ax.legend(loc="best")
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)

                fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4), layout="constrained")
                try:
                    fig.suptitle(f"{model_display_name(variant)} · {label}")
                    time_ax = fig.add_subplot(2, 1, 1)
                    epochs_ax = fig.add_subplot(2, 1, 2, sharex=time_ax)

                    durations = [item.duration_seconds for item in statistics]
                    time_ax.plot(counts, durations, color=train_color, marker=".")
                    time_ax.set_ylabel("Trainingszeit / s")
                    time_ax.tick_params(labelbottom=False)

                    epochs = [item.completed_epochs for item in statistics]
                    epochs_ax.plot(counts, epochs, color=train_color, marker=".")
                    limit_runs = [
                        (count, item.completed_epochs)
                        for count, item in zip(counts, statistics, strict=True)
                        if not item.stopped_early
                    ]
                    if limit_runs:
                        epochs_ax.scatter(
                            [count for count, _ in limit_runs],
                            [epoch for _, epoch in limit_runs],
                            color=train_color,
                            marker="x",
                            label="Epochenlimit erreicht",
                        )
                        epochs_ax.legend()

                    epochs_ax.set_ylabel("Ausgeführte Epochen")
                    epochs_ax.set_xlabel("Anzahl Trainingsmaschinen")
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    return output
