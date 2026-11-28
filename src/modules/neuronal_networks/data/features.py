"""Derive geometry features and operating coordinates from simulation CSVs."""

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config.config_mcad_parameters import (
    AXIS_LIST,
    CSV_PARAMETERS,
)
from src.modules.geometry.lambda_geometry import (
    LambdaValues,
    lambdas_from_geometry,
)
from src.modules.geometry.parameter_schema import GEOMETRY_INPUT_COLUMNS


def _add_lambda_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns: list[str] = LambdaValues.columns()

    lambda_values: NDArray[np.float64] = np.empty(
        (len(df), len(columns)),
        dtype=np.float64,
    )

    groups = df.groupby(
        list(GEOMETRY_INPUT_COLUMNS),
        sort=False,
        dropna=False,
    )

    for geometry_key, positions in groups.indices.items():
        if not isinstance(geometry_key, tuple):
            raise TypeError("Expected a tuple as geometry grouping key.")

        if len(geometry_key) != len(GEOMETRY_INPUT_COLUMNS):
            raise ValueError("Unexpected geometry grouping key length.")

        geometry: dict[str, float] = {
            name: value
            for name, value in zip(
                GEOMETRY_INPUT_COLUMNS,
                geometry_key,
                strict=True,
            )
        }

        lambdas: LambdaValues = lambdas_from_geometry(geometry)
        lambda_values[positions, :] = lambdas.to_array()

    df[columns] = lambda_values
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    raw_values: NDArray[np.float64] = df[CSV_PARAMETERS].to_numpy(dtype=np.float64)

    if not bool(np.isfinite(raw_values).all()):
        raise ValueError("Source data contains NaN or infinite values.")

    del raw_values

    # Validate geometry and calculate lambda columns centrally.
    df = _add_lambda_columns(df)

    for column in ("PeakCurrent", "RMSCurrentDensity"):
        if bool((df[column] <= 0).any()):
            raise ValueError(f"'{column}' must be strictly positive.")

    conductor_area = df["PeakCurrent"] / (np.sqrt(2) * df["RMSCurrentDensity"])

    positive_reference_columns = (
        "DCBusVoltage",
        "ReferenceSpeedRPM",
        "ReferenceKeFundamental",
        "ReferencePeakBackEMFPhase",
        "BaseSpeedRPM",
    )

    for column in positive_reference_columns:
        if bool((df[column] <= 0).any()):
            raise ValueError(f"'{column}' must be strictly positive.")

    if bool((df["ShaftSpeed"] < 0).any()):
        raise ValueError("'ShaftSpeed' must not be negative.")

    expected_base_speed = (
        df["DCBusVoltage"] / df["ReferenceKeFundamental"] * 60.0 / math.tau
    )

    if not np.allclose(
        df["BaseSpeedRPM"],
        expected_base_speed,
        rtol=1e-8,
        atol=1e-8,
    ):
        raise ValueError("BaseSpeedRPM is inconsistent with voltage and reference Ke.")

    df[AXIS_LIST[0]] = df["ShaftSpeed"] / df["BaseSpeedRPM"]

    if not np.allclose(
        df[AXIS_LIST[0]],
        df["ShaftSpeedNorm"],
        rtol=1e-8,
        atol=1e-9,
    ):
        raise ValueError("Stored normalized speed disagrees with reconstructed speed.")
    df[AXIS_LIST[1]] = df["RMSPhaseCurrent_Q"] / conductor_area
    df[AXIS_LIST[2]] = df["RMSPhaseCurrent_D"] / conductor_area

    return df
