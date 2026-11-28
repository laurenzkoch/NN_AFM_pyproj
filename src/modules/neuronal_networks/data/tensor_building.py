"""Build machine tensors using vectorized assignments within each geometry."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pandas.core.groupby.generic import DataFrameGroupBy

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.geometry.parameter_schema import GEOMETRY_INPUT_COLUMNS
from src.modules.neuronal_networks.data.tensors import MachineDataTensor


def create_machine_tensors(
    machine_groups: DataFrameGroupBy,
    map_indices: dict[str, dict[float, int]],
) -> MachineDataTensor:
    machine_count: int = len(machine_groups)

    geometry_array: NDArray[np.float32] = np.empty(
        (machine_count, len(MACHINE_DEFINITION)),
        dtype=np.float32,
    )

    physical_geometry: NDArray[np.float64] = np.empty(
        (machine_count, len(GEOMETRY_INPUT_COLUMNS)),
        dtype=np.float64,
    )

    map_array: NDArray[np.float32] = np.full(
        (
            machine_count,
            *(len(map_indices[name]) for name in AXIS_LIST),
            len(OUTPUT_NEURON_LIST),
        ),
        np.nan,
        dtype=np.float32,
    )

    axis_lookups: dict[str, pd.Series] = {
        name: pd.Series(
            map_indices[name],
            dtype=np.intp,
        )
        for name in AXIS_LIST
    }

    for machine_index, (geometry, frame) in enumerate(machine_groups):
        geometry_array[machine_index] = geometry
        physical_geometry[machine_index] = frame.iloc[0][list(GEOMETRY_INPUT_COLUMNS)]
        coordinates: list[NDArray[np.intp]] = []

        for axis_name in AXIS_LIST:
            mapped = axis_lookups[axis_name].reindex(frame[axis_name].to_numpy())

            if bool(mapped.isna().any()):
                raise ValueError(
                    f"Operating point is outside the reference grid: {axis_name}"
                )

            coordinates.append(mapped.to_numpy(dtype=np.intp))

        values: NDArray[np.float32] = frame[OUTPUT_NEURON_LIST].to_numpy(
            dtype=np.float32
        )

        map_array[(machine_index, *coordinates, slice(None))] = values

    missing_count: int = int(np.count_nonzero(np.isnan(map_array)))

    if missing_count:
        raise ValueError(
            f"Map tensor contains {missing_count} NaN values. "
            "Expected a complete reference grid for every machine."
        )

    return MachineDataTensor(
        geometry_tensor=torch.from_numpy(geometry_array),
        map_tensor=torch.from_numpy(map_array),
        physical_geometry=torch.from_numpy(physical_geometry),
    )


def merge_machine_data(
    sources: Sequence[MachineDataTensor],
) -> MachineDataTensor:
    """Return the original dataset when only one source is given."""
    if not sources:
        raise ValueError("At least one machine dataset is required.")

    if len(sources) == 1:
        return sources[0]

    physical_parts = [
        source.physical_geometry
        for source in sources
        if source.physical_geometry is not None
    ]
    if physical_parts and len(physical_parts) != len(sources):
        raise ValueError("Physical geometry is missing for some dataset sources.")

    return MachineDataTensor(
        geometry_tensor=torch.cat(
            [source.geometry_tensor for source in sources],
            dim=0,
        ),
        map_tensor=torch.cat(
            [source.map_tensor for source in sources],
            dim=0,
        ),
        physical_geometry=torch.cat(physical_parts, dim=0) if physical_parts else None,
    )
