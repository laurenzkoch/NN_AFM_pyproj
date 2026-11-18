from itertools import product
from pathlib import Path

import pytest
import torch

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.data_management.hashing import canonical_hash
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.pointwise import (
    POINT_FEATURE_NAMES,
    iter_point_batches,
    operating_point_grid,
)
from src.modules.neuronal_networks.data.tensors import (
    MachineDataTensor,
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.evaluation.export import save_evaluation
from src.modules.neuronal_networks.model_data_io.model_io import (
    load_bundle,
    save_bundle,
)
from src.modules.neuronal_networks.model_data_io.raw_model_export import (
    save_raw_model,
)
from src.modules.neuronal_networks.model_data_io.raw_model_loading import (
    load_raw_model,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.raw_networks import create_raw_networks
from src.modules.neuronal_networks.models.surrogate import (
    SubSurrogateModel,
    SurrogateModel,
)
from src.modules.neuronal_networks.optimization.experiment_config import (
    ExperimentConfigBuilder,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkSearchSpace,
)
from src.modules.neuronal_networks.optimization.study_resume import (
    validate_resume_config,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer


def test_point_batches_keep_geometry_and_target_in_grid_order() -> None:
    speed = (0.1, 0.8)
    q_density = (1.0, 5.0, 9.0)
    d_density = (-7.0, 0.0)
    axes = dict(zip(AXIS_LIST, (speed, q_density, d_density), strict=True))

    geometry = torch.zeros((2, len(MACHINE_DEFINITION)))
    geometry[0, 0] = 0.25
    geometry[1, 0] = 0.75

    maps = torch.arange(48, dtype=geometry.dtype).reshape(2, 2, 3, 2, 2)
    data = MachineDataTensor(geometry_tensor=geometry, map_tensor=maps)
    grid = operating_point_grid(
        axes,
        dtype=geometry.dtype,
        device=geometry.device,
    )

    batches = list(iter_point_batches(data, grid, channel_index=1, batch_size=7))

    assert [batch.targets.shape[0] for batch in batches] == [7, 7, 7, 3]

    inputs = torch.cat([batch.inputs for batch in batches])
    targets = torch.cat([batch.targets for batch in batches])

    expected_inputs = torch.tensor(
        [
            [*row.tolist(), rpm_norm, jq, jd]
            for row in geometry
            for rpm_norm, jq, jd in product(speed, q_density, d_density)
        ],
        dtype=geometry.dtype,
    )
    expected_targets = torch.arange(1, 48, 2, dtype=geometry.dtype).unsqueeze(1)

    assert inputs.shape == (24, 17)
    torch.testing.assert_close(inputs, expected_inputs)
    torch.testing.assert_close(targets, expected_targets)


@pytest.mark.training
def test_point_trainer_restores_best_weighted_validation_loss(
    tensor_data: TrainValidationTestDataTensors,
) -> None:
    training = tensor_data.train.select_channel(0)
    validation = tensor_data.validation.select_channel(0)

    network = MLP(
        num_input_neurons=len(POINT_FEATURE_NAMES),
        output_dims=(1,),
        hidden_layer_neurons=(),
    )

    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()

    trainer = NNTrainer(num_epochs=3, patience=2, weight_decay=0.0)
    result = trainer.start(
        neuronal_network=network,
        train_data=training,
        validation_data=validation,
        point_map_axes=tensor_data.map_axes,
        point_batch_size=32,
    )

    assert result is network
    assert any(
        bool(parameter.detach().ne(0).any().item())
        for parameter in network.parameters()
    )

    model = SurrogateModel([SubSurrogateModel(network)], pointwise=True)
    prediction = model.predict_grid(
        validation.geometry_tensor,
        tensor_data.map_axes,
        batch_size=17,
    )

    expected_mse = float(
        (prediction.double() - validation.map_tensor.double()).square().mean().item()
    )
    assert trainer.best_validation_loss == pytest.approx(
        expected_mse,
        rel=1e-6,
        abs=1e-8,
    )


def test_point_and_map_studies_cannot_share_trials(
    tensor_data: TrainValidationTestDataTensors,
) -> None:
    trainer = NNTrainer(num_epochs=2, patience=1)
    search_space = NetworkSearchSpace(
        max_num_layers=1,
        max_num_units_per_layer=8,
        unit_step=8,
    )

    def build(point_batch_size: int | None) -> dict[str, object]:
        return ExperimentConfigBuilder(
            data=tensor_data,
            trainer=trainer,
            network_type="MLP",
            channel_index=0,
            search_space=search_space,
            num_workers=1,
            seed=42,
            point_batch_size=point_batch_size,
        ).build()

    map_config = build(None)
    point_config = build(32)
    point_fingerprint = canonical_hash(point_config)

    assert canonical_hash(map_config) != point_fingerprint

    validate_resume_config(
        saved_config=point_config,
        saved_fingerprint=point_fingerprint,
        current_config=build(32),
    )

    for incompatible_config in (map_config, build(64)):
        with pytest.raises(ValueError, match="Experiment settings differ"):
            validate_resume_config(
                saved_config=point_config,
                saved_fingerprint=point_fingerprint,
                current_config=incompatible_config,
            )


def test_point_model_checkpoint_raw_model_and_evaluation_round_trip(
    tmp_path: Path,
    tensor_data: TrainValidationTestDataTensors,
) -> None:
    # Analytic prediction for channel c: q-current density + c.
    parts: list[SubSurrogateModel] = []

    for channel_index in range(len(OUTPUT_NEURON_LIST)):
        mlp = MLP(len(POINT_FEATURE_NAMES), (1,), ())
        linear = mlp.network[0]
        assert isinstance(linear, torch.nn.Linear)

        with torch.no_grad():
            linear.weight.zero_()
            linear.weight[0, POINT_FEATURE_NAMES.index(AXIS_LIST[1])] = 1.0
            linear.bias.fill_(float(channel_index))

        parts.append(SubSurrogateModel(mlp=mlp))

    model = SurrogateModel(parts, pointwise=True)

    checkpoint_path = tmp_path / "SurrogateModel.pt"
    save_bundle(
        path=checkpoint_path,
        model=model,
        data=tensor_data,
        metrics={},
        seed=42,
    )

    restored, checkpoint = load_bundle(checkpoint_path)
    assert restored.pointwise
    assert checkpoint["model_type"] == "pointwise_surrogate_model"
    assert checkpoint["feature_names"] == list(POINT_FEATURE_NAMES)

    q_axis = torch.as_tensor(
        tensor_data.map_axes[AXIS_LIST[1]],
        dtype=tensor_data.validation.map_tensor.dtype,
    )
    channel_offsets = torch.arange(len(OUTPUT_NEURON_LIST), dtype=q_axis.dtype)
    expected = (
        q_axis.reshape(1, 1, -1, 1, 1) + channel_offsets.reshape(1, 1, 1, 1, -1)
    ).expand_as(tensor_data.validation.map_tensor)

    actual = restored.predict_grid(
        tensor_data.validation.geometry_tensor,
        tensor_data.map_axes,
        batch_size=17,
    )

    torch.testing.assert_close(actual, expected)

    raw_path = tmp_path / "RawModel.json"
    save_raw_model(path=raw_path, model=restored, data=tensor_data)
    architecture = load_raw_model(raw_path)
    assert architecture.pointwise

    raw_networks = create_raw_networks(architecture, seed=42)
    fresh = raw_networks.surrogate
    assert fresh is not None
    assert fresh.pointwise
    assert raw_networks.fixed_autoencoders is None

    for part in fresh.submodels:
        assert part.mlp.num_input_neurons == 17
        assert part.mlp.output_dims == (1,)

    evaluation_path = save_evaluation(
        model_path=checkpoint_path,
        model=restored,
        data=tensor_data,
    )
    evaluation = torch.load(evaluation_path, map_location="cpu", weights_only=True)
    validation_export = evaluation["splits"]["validation"]
    expected_physical = (
        expected.double() * tensor_data.target_denominator.double()
        + tensor_data.target_minimum.double()
    )

    torch.testing.assert_close(
        validation_export["prediction_physical"],
        expected_physical,
    )
