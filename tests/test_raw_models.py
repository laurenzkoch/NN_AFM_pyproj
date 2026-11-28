import copy
import json
import logging
import shutil
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path

import pytest
import torch

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.tensors import (
    TrainTestDataTensors,
)
from src.modules.neuronal_networks.model_data_io.fixed_autoencoders import (
    load_fixed_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.raw_model_export import (
    save_raw_model,
)
from src.modules.neuronal_networks.model_data_io.raw_model_loading import (
    load_raw_model,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.raw_networks import (
    create_raw_networks,
)
from src.modules.neuronal_networks.models.surrogate import (
    SubSurrogateModel,
    SurrogateModel,
)
from src.modules.neuronal_networks.training.raw_training_service import (
    RawTrainingService,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import PipelineEvent
from tests.test_models import make_model


def combined_model(
    collection: AutoencoderCollection,
) -> SurrogateModel:
    return SurrogateModel(
        [
            SubSurrogateModel(
                MLP(
                    len(MACHINE_DEFINITION),
                    (cnn.latent_dim,),
                    (4,),
                ),
                cnn,
            )
            for cnn in collection.autoencoders
        ]
    )


def test_direct_raw_model_contains_no_weights_and_initializes_reproducibly(
    tmp_path: Path,
    tensor_data: TrainTestDataTensors,
) -> None:
    source = make_model()

    with torch.no_grad():
        for part in source.submodels:
            for parameter in part.mlp.parameters():
                parameter.fill_(123.0)

    path = tmp_path / "RawModel.json"

    save_raw_model(
        path=path,
        model=source,
        data=tensor_data,
    )

    text = path.read_text(encoding="utf-8")

    assert "state_dict" not in text
    assert "123.0" not in text

    architecture = load_raw_model(path)

    state = torch.get_rng_state().clone()

    first = create_raw_networks(
        architecture,
        seed=7,
    )
    second = create_raw_networks(
        architecture,
        seed=7,
    )

    torch.testing.assert_close(
        torch.get_rng_state(),
        state,
        rtol=0,
        atol=0,
    )

    assert first.surrogate is not None
    assert second.surrogate is not None
    assert first.fixed_autoencoders is None

    for left, right in zip(
        first.surrogate.submodels,
        second.surrogate.submodels,
        strict=True,
    ):
        for a, b in zip(
            left.mlp.parameters(),
            right.mlp.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(
                a,
                b,
                rtol=0,
                atol=0,
            )

            assert not torch.all(a == 123.0)


def test_combined_raw_bundle_preserves_cnn_weights_after_moving(
    tmp_path: Path,
    combined_tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
) -> None:
    folder = tmp_path / "original"

    save_raw_model(
        path=folder / "RawModel.json",
        model=combined_model(trained_cnns),
        data=combined_tensor_data,
        autoencoders=trained_cnns,
    )

    shutil.move(
        folder,
        tmp_path / "moved",
    )

    path = tmp_path / "moved" / "RawModel.json"

    architecture = load_raw_model(path)
    loaded = load_fixed_autoencoders(
        path,
        architecture,
    )

    assert loaded is not None

    assert loaded.source_hashes == trained_cnns.source_hashes
    assert loaded.split_machine_ids == trained_cnns.split_machine_ids
    assert loaded.map_axes == trained_cnns.map_axes

    torch.testing.assert_close(
        loaded.target_minimum,
        trained_cnns.target_minimum,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        loaded.target_denominator,
        trained_cnns.target_denominator,
        rtol=0,
        atol=0,
    )

    for original, restored in zip(
        trained_cnns.autoencoders,
        loaded.autoencoders,
        strict=True,
    ):
        assert not restored.training

        for a, b in zip(
            original.parameters(),
            restored.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(
                a,
                b,
                rtol=0,
                atol=0,
            )

            assert not b.requires_grad
            assert b.grad is None

    with pytest.raises(
        ValueError,
        match="Supply",
    ):
        create_raw_networks(
            architecture,
            seed=1,
        )

    networks = create_raw_networks(
        architecture,
        seed=1,
        fixed_autoencoders=loaded,
    )

    assert networks.autoencoders == ()
    assert networks.fixed_autoencoders is loaded


def test_changed_fixed_checkpoint_is_rejected(
    tmp_path: Path,
    combined_tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
) -> None:
    path = tmp_path / "RawModel.json"

    save_raw_model(
        path=path,
        model=combined_model(trained_cnns),
        data=combined_tensor_data,
        autoencoders=trained_cnns,
    )

    architecture = load_raw_model(path)

    assert architecture.fixed_autoencoders is not None

    checkpoint_path = tmp_path / architecture.fixed_autoencoders.filename

    with checkpoint_path.open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(
        ValueError,
        match="hash differs",
    ):
        load_fixed_autoencoders(
            path,
            architecture,
        )


@pytest.mark.training
def test_combined_training_changes_mlps_but_preserves_cnns(
    combined_tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
    tmp_path: Path,
    event_queues: tuple[
        ProcessQueue[PipelineEvent],
        ProcessQueue[logging.LogRecord],
    ],
) -> None:
    path = tmp_path / "RawModel.json"

    save_raw_model(
        path=path,
        model=combined_model(trained_cnns),
        data=combined_tensor_data,
        autoencoders=trained_cnns,
    )

    architecture = load_raw_model(path)
    fixed = load_fixed_autoencoders(
        path,
        architecture,
    )

    assert fixed is not None

    before = [
        [parameter.detach().clone() for parameter in cnn.parameters()]
        for cnn in fixed.autoencoders
    ]

    fresh = create_raw_networks(
        architecture,
        seed=11,
        fixed_autoencoders=fixed,
    )

    assert fresh.surrogate is not None

    initial_mlps = [
        [parameter.detach().clone() for parameter in part.mlp.parameters()]
        for part in fresh.surrogate.submodels
    ]

    del fresh

    progress, _ = event_queues

    service = RawTrainingService(
        architecture=architecture,
        data=combined_tensor_data,
        trainer=NNTrainer(
            num_epochs=2,
            patience=1,
        ),
        seed=11,
        progress_queue=progress,
        cancellation=CancellationToken(),
        fixed_autoencoders=fixed,
    )

    service.run()

    assert isinstance(
        service.result,
        SurrogateModel,
    )

    for cnn, initial in zip(
        fixed.autoencoders,
        before,
        strict=True,
    ):
        for actual, expected in zip(
            cnn.parameters(),
            initial,
            strict=True,
        ):
            torch.testing.assert_close(
                actual,
                expected,
                rtol=0,
                atol=0,
            )

            assert not actual.requires_grad
            assert actual.grad is None

    for part, initial in zip(
        service.result.submodels,
        initial_mlps,
        strict=True,
    ):
        assert any(
            not torch.equal(actual, expected)
            for actual, expected in zip(
                part.mlp.parameters(),
                initial,
                strict=True,
            )
        )

    events = [progress.get(timeout=5) for _ in OUTPUT_NEURON_LIST]

    assert all(event.outcome == "training_channel_completed" for event in events)

    assert sum(event.increment for event in events) == len(OUTPUT_NEURON_LIST)


def test_owned_normalization_matches_copying_mode(
    combined_tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
) -> None:
    data = copy.deepcopy(combined_tensor_data)

    data.target_minimum.fill_(-3.0)
    data.target_denominator.fill_(2.0)

    for split in (
        data.train,
        data.test,
    ):
        split.map_tensor.add_(3.0).div_(2.0)

    expected = trained_cnns.prepare_data(data)

    geometry = data.train.geometry_tensor

    actual = trained_cnns.prepare_data(
        data,
        copy_data=False,
    )

    assert actual is data
    assert actual.train.geometry_tensor is geometry

    torch.testing.assert_close(
        actual.train.map_tensor,
        expected.train.map_tensor,
    )
    torch.testing.assert_close(
        actual.test.map_tensor,
        expected.test.map_tensor,
    )

    for name in AXIS_LIST:
        assert (actual.map_axes[name] == expected.map_axes[name]).all()


@pytest.mark.parametrize(
    "problem",
    [
        "channels",
        "output_dims",
        "version",
        "extra_field",
    ],
)
def test_incompatible_raw_architecture_is_rejected(
    tmp_path: Path,
    tensor_data: TrainTestDataTensors,
    problem: str,
) -> None:
    path = tmp_path / "RawModel.json"

    save_raw_model(
        path=path,
        model=make_model(),
        data=tensor_data,
    )

    raw = json.loads(path.read_text(encoding="utf-8"))

    if problem == "channels":
        raw["channel_names"][-1] = "MagnetLoss"

    elif problem == "output_dims":
        raw["channels"][0]["mlp"]["output_dims"] = [1]

    elif problem == "version":
        raw["format_version"] = 99

    else:
        raw["state_dict"] = {}

    path.write_text(
        json.dumps(raw),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_raw_model(path)


def test_autoencoder_training_machines_are_rejected_as_combined_test(
    tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
) -> None:
    from dataclasses import replace

    from src.modules.neuronal_networks.data.tensors import (
        MachineDataTensor,
    )

    data = replace(
        tensor_data,
        test=MachineDataTensor(
            tensor_data.train.geometry_tensor[:1].clone(),
            tensor_data.train.map_tensor[:1].clone(),
        ),
        split_machine_ids={
            "train": tuple(f"new-{index}" for index in range(5)),
            "test": ("train-0",),
        },
    )

    with pytest.raises(
        ValueError,
        match="combined model's test split",
    ):
        trained_cnns.prepare_data(data)


def test_autoencoder_training_machines_are_rejected_as_combined_training(
    tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
) -> None:
    with pytest.raises(ValueError, match="combined model's train split"):
        trained_cnns.prepare_data(tensor_data)


def test_magnet_loss_remains_in_csv_but_not_in_nn_tensors(
    tmp_path: Path,
) -> None:
    from src.modules.neuronal_networks.data.loading import (
        DataLoader,
    )
    from tests.conftest import make_frame, write_frame

    frame = make_frame()

    assert "MagnetLoss" in frame.columns

    write_frame(
        tmp_path / "training.csv",
        frame,
    )

    write_frame(tmp_path / "test.csv", make_frame(1, 20))
    data = DataLoader(tmp_path).load("training.csv")

    assert "MagnetLoss" not in OUTPUT_NEURON_LIST
    assert len(OUTPUT_NEURON_LIST) == 6
    assert data.train.map_tensor.shape[-1] == 6
    assert data.target_minimum.shape == (6,)
