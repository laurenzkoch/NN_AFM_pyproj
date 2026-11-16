"""Geometry normalization and training-derived target scaling."""

from torch import Tensor

from src.config.config_mcad_parameters import (
    GEO_PARAMETERS,
    GEO_PARAMETERS_MIN_MAX_DICT,
)


def normalize_geometry_(geometry: Tensor) -> Tensor:
    for index, column_name in enumerate(GEO_PARAMETERS):
        minimum, maximum = GEO_PARAMETERS_MIN_MAX_DICT[column_name]
        denominator = max(maximum - minimum, 1e-8)

        geometry[..., index] = (geometry[..., index] - minimum) / denominator

    return geometry


def fit_map_scaling(train_maps: Tensor) -> tuple[Tensor, Tensor]:
    minimum: Tensor = train_maps.amin(dim=(0, 1, 2, 3))
    maximum: Tensor = train_maps.amax(dim=(0, 1, 2, 3))
    denominator: Tensor = (maximum - minimum).clamp_min(1e-8)

    return minimum, denominator


def normalize_map_(
    maps: Tensor,
    minimum: Tensor,
    denominator: Tensor,
) -> None:
    maps.sub_(minimum)
    maps.div_(denominator)
