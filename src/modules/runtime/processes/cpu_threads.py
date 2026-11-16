"""Configure numerical thread pools before importing numerical libraries."""

import os


def configure_numeric_threads(threads: int) -> None:
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer.")

    value: str = str(threads)

    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = value
