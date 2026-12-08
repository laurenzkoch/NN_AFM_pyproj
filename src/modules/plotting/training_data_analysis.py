"""Plot the physical geometry of the machines used by a training run."""

from itertools import batched, combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from torch import Tensor

from src.modules.plotting.fonts import require_arial
from src.modules.plotting.prediction_base import (
    A4_LANDSCAPE_WIDTH_MM,
    DATASET_STYLES,
    thesis_plot_style,
)


def _geometry_array(data: Tensor, column_count: int) -> NDArray[np.float64]:
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != column_count:
        raise ValueError("Expected one row per machine and one value per plot axis.")

    values: NDArray[np.float64] = data.detach().cpu().double().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Training data analysis contains non-finite values.")
    return values


def create_training_data_analysis(
    model_directory: Path,
    train_geometry: Tensor,
    test_geometry: Tensor,
    axis_labels: tuple[str, ...],
) -> Path:
    require_arial()
    if len(axis_labels) < 2:
        raise ValueError("Training data analysis requires at least two columns.")

    geometry = {
        "train": _geometry_array(train_geometry, len(axis_labels)),
        "test": _geometry_array(test_geometry, len(axis_labels)),
    }
    pairs = tuple(combinations(range(len(axis_labels)), 2))
    pages = tuple(batched(pairs, 4))

    output = model_directory / "result_plots" / "training_data_analysis.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=output.parent, suffix=".pdf", delete=False) as file:
        temporary = Path(file.name)

    try:
        with (
            mpl.rc_context(rc=thesis_plot_style(A4_LANDSCAPE_WIDTH_MM)),
            PdfPages(temporary, metadata={"Title": "Trainingsdatenanalyse"}) as pdf,
        ):
            for page_number, page_pairs in enumerate(pages, start=1):
                fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4), layout="constrained")
                try:
                    grid = fig.add_gridspec(3, 2, height_ratios=(0.18, 1.0, 1.0))
                    fig.suptitle(
                        f"Trainingsdatenanalyse · Seite {page_number}/{len(pages)}"
                    )
                    legend = fig.add_subplot(grid[0, :])
                    legend.set_axis_off()
                    legend.legend(
                        handles=[
                            Line2D(
                                [],
                                [],
                                marker=dataset.marker,
                                color=dataset.color,
                                linestyle="none",
                                label=f"{dataset.label} ({len(geometry[dataset.split_name])})",
                            )
                            for dataset in DATASET_STYLES
                        ],
                        loc="center",
                        ncol=len(DATASET_STYLES),
                        frameon=False,
                    )

                    for index, (x, y) in enumerate(page_pairs):
                        ax = fig.add_subplot(grid[1 + index // 2, index % 2])
                        for dataset in DATASET_STYLES:
                            values = geometry[dataset.split_name]
                            ax.scatter(
                                values[:, x],
                                values[:, y],
                                color=dataset.color,
                                marker=dataset.marker,
                                alpha=dataset.alpha,
                                s=dataset.marker_size,
                                edgecolors="none",
                                rasterized=False,
                            )
                        ax.set_xlabel(axis_labels[x])
                        ax.set_ylabel(axis_labels[y])

                    pdf.savefig(fig)
                finally:
                    plt.close(fig)

        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    return output
