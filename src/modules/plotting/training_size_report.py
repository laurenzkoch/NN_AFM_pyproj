"""Plot test accuracy and training effort against the training-set size."""

import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.application.final_training_export import TrainingSizeResult
from src.modules.neuronal_networks.models.variants import (
    ModelVariant,
    model_display_name,
)
from src.modules.plotting.fonts import require_arial
from src.modules.plotting.prediction_base import (
    A4_LANDSCAPE_WIDTH_MM,
    A4_PORTRAIT_WIDTH_MM,
    CHANNEL_LABELS,
    DATASET_STYLES,
    PREDICTION_STYLE,
    thesis_plot_style,
)


def _save_methodology_page(
    pdf: PdfPages,
    variant: ModelVariant,
    runs: Sequence[TrainingSizeResult],
) -> None:
    counts = sorted({run.machine_count for run in runs})
    seeds = sorted({run.seed for run in runs})
    test_counts = sorted({run.test_machine_count for run in runs})
    worker_counts = {run.final_training_workers for run in runs}
    thread_counts = {run.torch_threads_per_operation for run in runs}

    if len(counts) == 1:
        size_text = f"{counts[0]} Maschine(n)"
    elif len(counts) == counts[-1] - counts[0] + 1:
        size_text = f"{counts[0]} bis {counts[-1]} Maschinen, jede ganzzahlige Größe"
    elif len(counts) <= 12:
        size_text = ", ".join(map(str, counts)) + " Maschinen"
    else:
        size_text = (
            f"{len(counts)} ausgewertete Größen zwischen {counts[0]} und "
            f"{counts[-1]} Maschinen. Die Größen sind in den Diagrammen dargestellt."
        )

    def format_configuration(values: set[int | None]) -> str:
        recorded = sorted(value for value in values if value is not None)
        labels = [str(value) for value in recorded]
        if None in values:
            labels.append("nicht protokolliert")
        return ", ".join(labels)

    sections = (
        (
            "Stichprobe",
            f"Trainingsgrößen: {size_text}. "
            f"Testmaschinen je Lauf: {', '.join(map(str, test_counts))}. "
            f"Seed: {', '.join(map(str, seeds))}. "
            "Die Trainingsmengen sind geschachtelt und werden aus einer "
            "zufällig permutierten Reihenfolge der Maschinen gebildet. "
            "Die finale Reihe verwendet dieselben Testmaschinen für alle Größen.",
        ),
        (
            "Training und Modellauswahl",
            "Für jede Zielgröße bleibt die in der Optimierung ausgewählte "
            "Architektur über alle Trainingsgrößen fest. Die zu trainierenden "
            "Netze starten für jede Größe mit frisch initialisierten Gewichten. "
            "Der im Projekt als Test bezeichnete Datensatz dient auch der "
            "Architekturauswahl und dem Early Stopping. Er ist daher kein "
            "unabhängiger Datensatz für die abschließende Modellbewertung.",
        ),
        (
            "Auswertung",
            "Die Schwellenmarkierung kennzeichnet die früheste ausgewertete "
            "Trainingsgröße, ab der alle folgenden Test-R²-Werte über der "
            "Schwelle liegen. Zusätzlich wird das höchste Test-R² mit der "
            "zugehörigen Anzahl an Trainingsmaschinen markiert. Bei Gleichstand "
            "wird die kleinere Trainingsgröße angegeben.",
        ),
        (
            "Rechenkonfiguration",
            f"Parallele Trainingsläufe: {format_configuration(worker_counts)}. "
            f"Interne PyTorch-Threads: {format_configuration(thread_counts)}. "
            "Die Trainingsdauer wird je Zielgröße gemessen. Bei Parallelbetrieb "
            "kann sie durch gleichzeitig laufende Trainings beeinflusst werden.",
        ),
        (
            "Interpretation",
            "Die Lernkurven zeigen den beobachteten Verlauf der gespeicherten "
            "Trainingsreihe. Die Variation zwischen unabhängig gezogenen "
            "Maschinenreihenfolgen wurde in dieser Darstellung nicht geschätzt.",
        ),
    )

    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    try:
        fig.text(0.10, 0.94, "Methodik der Trainingsgrößenstudie", fontsize=16)
        fig.text(0.10, 0.905, model_display_name(variant), fontsize=11, color="0.35")

        y = 0.85
        for heading, paragraph in sections:
            fig.text(0.10, y, heading, fontsize=11, weight="bold", va="top")
            wrapped = fill(paragraph, width=86)
            fig.text(0.10, y - 0.028, wrapped, fontsize=10, va="top", linespacing=1.4)
            y -= 0.056 + 0.018 * len(wrapped.splitlines())

        pdf.savefig(fig)
    finally:
        plt.close(fig)


@mpl.rc_context(rc=thesis_plot_style(A4_LANDSCAPE_WIDTH_MM))
def _save_r2_page(
    pdf: PdfPages,
    *,
    title: str,
    counts: Sequence[int],
    train_r2: Sequence[float],
    test_r2: Sequence[float],
    durations: Sequence[float],
    duration_label: str,
    train_color: str,
    test_color: str,
) -> None:
    threshold = 0.99
    stable_above: tuple[int, float, float] | None = None

    for count, score, duration in reversed(
        list(zip(counts, test_r2, durations, strict=True))
    ):
        if not math.isfinite(score) or score <= threshold:
            break

        stable_above = (count, score, duration)

    max_point = max(
        (
            (count, score, duration)
            for count, score, duration in zip(
                counts, test_r2, durations, strict=True
            )
            if math.isfinite(score)
        ),
        key=lambda point: (point[1], -point[0]),
        default=None,
    )

    fig = plt.figure(
        figsize=(A4_LANDSCAPE_WIDTH_MM / 25.4, A4_PORTRAIT_WIDTH_MM / 25.4),
        layout="constrained",
    )
    try:
        fig.suptitle(title)
        accuracy_ax = fig.add_subplot()
        accuracy_ax.plot(
            counts,
            train_r2,
            color=train_color,
            linestyle="--",
            linewidth=1.2,
            label="Training",
        )
        accuracy_ax.plot(
            counts,
            test_r2,
            color=test_color,
            linewidth=1.5,
            label="Test",
        )
        accuracy_ax.axhline(
            threshold,
            color="0.45",
            linestyle=":",
            linewidth=1.0,
            label="Schwelle R² = 0,990",
        )

        threshold_text = str(threshold).replace(".", ",")

        if stable_above is not None and stable_above != max_point:
            count, score, duration = stable_above
            accuracy_ax.scatter(
                count,
                score,
                s=45,
                facecolors="white",
                edgecolors=test_color,
                linewidths=1.5,
                zorder=4,
                label=(
                    f"R² ab {count} Maschinen durchgehend über "
                    f"{threshold_text}\n{duration_label}: {duration:.2f} s"
                ),
            )

        if max_point is not None:
            count, score, duration = max_point
            score_text = f"{score:.3f}".replace(".", ",")
            label = f"Maximales Test-R²: {score_text} bei {count} Maschinen"

            if max_point == stable_above:
                label += (
                    f"\nAb dieser Trainingsgröße durchgehend über {threshold_text}"
                )

            accuracy_ax.scatter(
                count,
                max(score, -0.2),
                marker="v" if score < -0.2 else "D",
                s=58,
                color=test_color,
                edgecolors="white",
                linewidths=1.0,
                zorder=5,
                clip_on=False,
                label=f"{label}\n{duration_label}: {duration:.2f} s",
            )
        else:
            accuracy_ax.set_title(
                "Keine gültigen Test-R²-Werte",
                loc="left",
                fontsize=10,
            )

        accuracy_ax.set_xlabel("Anzahl Trainingsmaschinen")
        accuracy_ax.set_ylabel("Bestimmtheitsmaß R²")
        accuracy_ax.set_ylim(-0.2, 1.0)
        accuracy_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        accuracy_ax.set_axisbelow(True)
        accuracy_ax.grid(visible=False, axis="x")
        accuracy_ax.grid(axis="y", color="0.88", linewidth=0.6)
        accuracy_ax.legend(loc="lower right", frameon=False)
        pdf.savefig(fig)
    finally:
        plt.close(fig)


def _mean_r2(values: Sequence[float | None]) -> float:
    defined = [value for value in values if value is not None and math.isfinite(value)]
    if not defined or len(defined) != len(values):
        return math.nan

    return math.fsum(defined) / len(defined)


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
            _save_methodology_page(pdf, variant, runs)
            _save_r2_page(
                pdf,
                title=(
                    f"{model_display_name(variant)} · Mittleres R² über alle Zielgrößen"
                ),
                counts=counts,
                train_r2=[_mean_r2(run.train_r2) for run in runs],
                test_r2=[_mean_r2(run.test_r2) for run in runs],
                durations=[
                    math.fsum(channel.duration_seconds for channel in run.channels)
                    for run in runs
                ],
                duration_label="Summe der Kanaltrainingszeiten",
                train_color=train_color,
                test_color=test_color,
            )

            for index, channel_name in enumerate(OUTPUT_NEURON_LIST):
                label, _ = CHANNEL_LABELS[channel_name]
                statistics = [run.channels[index] for run in runs]
                values = [run.test_r2[index] for run in runs]
                test_r2 = [math.nan if value is None else value for value in values]
                train_values = [run.train_r2[index] for run in runs]
                train_r2 = [
                    math.nan if value is None else value for value in train_values
                ]

                _save_r2_page(
                    pdf,
                    title=f"{model_display_name(variant)} · {label}",
                    counts=counts,
                    train_r2=train_r2,
                    test_r2=test_r2,
                    durations=[item.duration_seconds for item in statistics],
                    duration_label="Trainingsdauer des Kanals",
                    train_color=train_color,
                    test_color=test_color,
                )

                with mpl.rc_context(rc=thesis_plot_style(A4_PORTRAIT_WIDTH_MM)):
                    fig = plt.figure(
                        figsize=(
                            A4_PORTRAIT_WIDTH_MM / 25.4,
                            A4_LANDSCAPE_WIDTH_MM / 25.4,
                        ),
                        layout="constrained",
                    )
                    try:
                        fig.suptitle(f"{model_display_name(variant)} · {label}")
                        time_ax = fig.add_subplot(2, 1, 1)
                        epochs_ax = fig.add_subplot(2, 1, 2, sharex=time_ax)

                        durations = [item.duration_seconds for item in statistics]
                        time_ax.plot(counts, durations, color=train_color, marker=".")
                        time_ax.set_ylabel("Trainingsdauer je Kanal [s]")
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
                                label="Maximale Anzahl an Epochen erreicht",
                            )
                            epochs_ax.legend()

                        epochs_ax.set_ylabel("Anzahl ausgeführter Epochen")
                        epochs_ax.set_xlabel("Anzahl Trainingsmaschinen")
                        epochs_ax.set_ylim(0.0, 4000)
                        epochs_ax.xaxis.set_major_locator(MaxNLocator(integer=True))

                        for axis in (time_ax, epochs_ax):
                            axis.set_axisbelow(True)
                            axis.grid(visible=False, axis="x")
                            axis.grid(axis="y", color="0.88")

                        pdf.savefig(fig)
                    finally:
                        plt.close(fig)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    return output
