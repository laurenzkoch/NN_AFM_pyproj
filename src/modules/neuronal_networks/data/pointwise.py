"""Generate bounded point batches from machine-based map datasets."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.config.config_mcad_parameters import AXIS_LIST
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.tensors import MachineDataTensor

type MapAxes = Mapping[
    str,
    Sequence[float] | NDArray[np.float64] | Tensor,
]

POINT_FEATURE_NAMES: tuple[str, ...] = (
    *MACHINE_DEFINITION,
    *AXIS_LIST,
)

DEFAULT_POINT_BATCH_SIZE: int = 1024


@dataclass(frozen=True, slots=True)
class PointBatch:
    inputs: Tensor
    targets: Tensor


def operating_point_grid(
    map_axes: MapAxes,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Build coordinates in the same axis order as the map tensors."""
    axes: list[Tensor] = []

    for name in AXIS_LIST:
        values = torch.as_tensor(
            map_axes[name],
            dtype=dtype,
            device=device,
        )

        if values.ndim != 1 or values.numel() == 0:
            raise ValueError(f"Operating axis must be a nonempty vector: {name}")

        if not bool(torch.isfinite(values).all().item()):
            raise ValueError(f"Operating axis contains non-finite values: {name}")

        if values.numel() > 1 and not bool((values[1:] > values[:-1]).all().item()):
            raise ValueError(f"Operating axis must be strictly increasing: {name}")

        axes.append(values)

    return torch.cartesian_prod(*axes)


def combine_point_inputs(
    geometry: Tensor,
    operating_points: Tensor,
) -> Tensor:
    """Combine matching geometry and operating-point rows."""
    if geometry.ndim != 2 or geometry.shape[1] != len(MACHINE_DEFINITION):
        raise ValueError("Point inputs require the configured geometry features.")

    if (
        operating_points.ndim != 2
        or operating_points.shape[1] != len(AXIS_LIST)
        or operating_points.shape[0] != geometry.shape[0]
    ):
        raise ValueError("Each geometry row requires one operating-point row.")

    if (
        not geometry.is_floating_point()
        or not operating_points.is_floating_point()
        or geometry.dtype != operating_points.dtype
        or geometry.device != operating_points.device
    ):
        raise ValueError(
            "Geometry and operating points require matching "
            "floating-point dtype and device."
        )

    return torch.cat(
        (geometry, operating_points),
        dim=1,
    )


def iter_point_batches(
    data: MachineDataTensor,
    operating_points: Tensor,
    *,
    channel_index: int,
    batch_size: int = DEFAULT_POINT_BATCH_SIZE,
) -> Iterator[PointBatch]:
    """Yield points without retaining expanded geometry tensors."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Point batch size must be a positive integer.")

    geometry: Tensor = data.geometry_tensor
    maps: Tensor = data.map_tensor

    if (
        geometry.ndim != 2
        or geometry.shape[1] != len(MACHINE_DEFINITION)
        or geometry.shape[0] == 0
        or maps.ndim != 5
        or maps.shape[0] != geometry.shape[0]
        or any(size == 0 for size in maps.shape)
    ):
        raise ValueError("Invalid machine data for pointwise processing.")

    if type(channel_index) is not int or not 0 <= channel_index < maps.shape[-1]:
        raise ValueError("Output channel index is out of range.")

    if (
        not geometry.is_floating_point()
        or maps.dtype != geometry.dtype
        or maps.device != geometry.device
    ):
        raise ValueError(
            "Geometry and maps require matching floating-point dtype and device."
        )

    speed_count, q_count, d_count = maps.shape[1:4]
    points_per_machine: int = speed_count * q_count * d_count

    if (
        operating_points.shape != (points_per_machine, len(AXIS_LIST))
        or operating_points.dtype != geometry.dtype
        or operating_points.device != geometry.device
    ):
        raise ValueError("Operating points do not match the machine map grid.")

    total_points: int = geometry.shape[0] * points_per_machine

    for start in range(0, total_points, batch_size):
        stop: int = min(start + batch_size, total_points)

        flat_indices: Tensor = torch.arange(
            start,
            stop,
            dtype=torch.long,
            device=geometry.device,
        )

        machine_indices: Tensor = flat_indices // points_per_machine
        point_indices: Tensor = flat_indices % points_per_machine

        speed_indices: Tensor = point_indices // (q_count * d_count)
        q_indices: Tensor = (point_indices // d_count) % q_count
        d_indices: Tensor = point_indices % d_count

        inputs: Tensor = combine_point_inputs(
            geometry[machine_indices],
            operating_points[point_indices],
        )

        targets: Tensor = maps[
            machine_indices,
            speed_indices,
            q_indices,
            d_indices,
            channel_index,
        ].unsqueeze(1)

        yield PointBatch(
            inputs=inputs,
            targets=targets,
        )

        del inputs, targets
