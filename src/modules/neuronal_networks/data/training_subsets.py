"""Build one training subset while keeping the existing test machines."""

from dataclasses import replace

from torch import Tensor

from src.modules.neuronal_networks.data.normalization import (
    fit_map_scaling,
    normalize_map_,
)
from src.modules.neuronal_networks.data.tensors import (
    MachineDataTensor,
    TrainTestDataTensors,
)


def build_training_subset(
    data: TrainTestDataTensors,
    indices: Tensor,
    *,
    keep_target_scaling: bool,
) -> TrainTestDataTensors:
    if indices.ndim != 1 or indices.numel() == 0:
        raise ValueError("Expected a nonempty vector of training machine indices.")

    original = data.train
    physical_geometry = original.physical_geometry
    training = MachineDataTensor(
        geometry_tensor=original.geometry_tensor.index_select(0, indices),
        map_tensor=original.map_tensor.index_select(0, indices),
        physical_geometry=(
            None
            if physical_geometry is None
            else physical_geometry.index_select(0, indices)
        ),
    )
    train_ids = data.split_machine_ids["train"]
    split_ids = {
        **data.split_machine_ids,
        "train": tuple(train_ids[index] for index in indices.tolist()),
    }

    subset = replace(data, train=training, split_machine_ids=split_ids)
    if keep_target_scaling:
        return subset

    training.map_tensor.mul_(data.target_denominator).add_(data.target_minimum)
    minimum, denominator = fit_map_scaling(training.map_tensor)
    normalize_map_(training.map_tensor, minimum, denominator)

    test_maps = data.test.map_tensor.clone()
    test_maps.mul_(data.target_denominator).add_(data.target_minimum)
    normalize_map_(test_maps, minimum, denominator)

    return replace(
        subset,
        test=replace(data.test, map_tensor=test_maps),
        target_minimum=minimum,
        target_denominator=denominator,
    )
