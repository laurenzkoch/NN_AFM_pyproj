from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.data_management.hashing import file_sha256
from src.modules.geometry.parameter_schema import GEOMETRY_INPUT_COLUMNS
from src.modules.neuronal_networks.data.features import (
    prepare_features,
)
from src.modules.neuronal_networks.data.identity import (
    require_disjoint_split_ids,
)
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.evaluation.metrics import (
    calc_mse,
    calc_r_squared_report,
)
from tests.conftest import make_frame, write_frame


def test_configured_channel_metrics_and_constant_reference() -> None:
    channel_count: int = len(OUTPUT_NEURON_LIST)

    reference = (
        torch.arange(4, dtype=torch.float64).reshape(4, 1).repeat(1, channel_count)
    )

    assert calc_mse(reference, reference) == 0.0
    assert calc_r_squared_report(reference, reference).mean == 1.0

    offsets = (
        torch.arange(
            channel_count,
            dtype=torch.float64,
        )
        / 10.0
    )

    prediction = reference + offsets

    expected_mse: float = (
        sum((index / 10.0) ** 2 for index in range(channel_count)) / channel_count
    )

    # Die Referenzwerte 0, 1, 2, 3 haben eine Populationsvarianz von 1.25.
    expected_r_squared: float = 1.0 - expected_mse / 1.25

    assert calc_mse(reference, prediction) == pytest.approx(expected_mse)

    report = calc_r_squared_report(reference, prediction)

    assert report.mean == pytest.approx(expected_r_squared)
    assert len(report.per_channel) == channel_count

    reference[:, 0] = 0.0

    assert calc_r_squared_report(reference, prediction).mean is None


@pytest.mark.parametrize("problem", ["shape", "nan", "inf", "empty"])
def test_metrics_reject_invalid_inputs(problem: str) -> None:
    reference = torch.ones((4, len(OUTPUT_NEURON_LIST)))
    prediction = reference.clone()
    if problem == "shape":
        prediction = prediction[:, :1]
    elif problem == "nan":
        prediction[0, 0] = float("nan")
    elif problem == "inf":
        reference[0, 0] = float("inf")
    else:
        reference = reference[:0]
        prediction = prediction[:0]
    with pytest.raises(ValueError):
        calc_mse(reference, prediction)


def test_loader_normalizes_using_training_only_and_preserves_sources(
    tmp_path: Path,
) -> None:
    frame = make_frame()
    external = make_frame(1, 20)
    external.loc[:, OUTPUT_NEURON_LIST] = 2_000_000.0
    external.loc[:, "SystemEfficiency"] = 95.0
    main_path = tmp_path / "main.csv"
    test_path = tmp_path / "test.csv"
    write_frame(main_path, frame)
    write_frame(test_path, external)
    before = {path: file_sha256(path) for path in (main_path, test_path)}
    data = DataLoader(tmp_path).load("main.csv", ("test.csv",))
    assert data.test is not None
    assert data.target_denominator.max().item() < 1_000_000
    assert data.test.map_tensor.min().item() > 1
    for split in (data.train, data.test):
        assert torch.isfinite(split.geometry_tensor).all()
        assert torch.isfinite(split.map_tensor).all()
    require_disjoint_split_ids(data.split_machine_ids)
    assert data.source_hashes == {
        "main.csv": before[main_path],
        "test.csv": before[test_path],
    }
    assert all(file_sha256(path) == digest for path, digest in before.items())


def test_loader_rejects_overlapping_external_test_machines(tmp_path: Path) -> None:
    frame = make_frame()
    write_frame(tmp_path / "main.csv", frame)
    write_frame(tmp_path / "test.csv", frame)
    write_frame(tmp_path / "overlap.csv", frame.copy())
    with pytest.raises(ValueError, match="Overlapping machines"):
        DataLoader(tmp_path).load("main.csv", ("overlap.csv",))


@pytest.mark.parametrize(
    "column",
    [
        "RMSCurrentDensity",
        "PeakCurrent",
        "Magnet_Length",
        "Slot_Depth",
        "DCBusVoltage",
        "ReferenceSpeedRPM",
        "ReferenceKeFundamental",
        "ReferencePeakBackEMFPhase",
        "BaseSpeedRPM",
    ],
)
def test_zero_denominators_are_rejected(column: str) -> None:
    frame = make_frame(1)
    frame.loc[0, column] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        prepare_features(frame)


def test_incomplete_machine_is_removed_as_a_whole(tmp_path: Path) -> None:
    frame = make_frame()
    write_frame(tmp_path / "main.csv", frame.drop(index=0))
    write_frame(tmp_path / "test.csv", make_frame(1, 20))
    data = DataLoader(tmp_path).load("main.csv")
    assert len(data.split_machine_ids["train"]) == 5


def test_duplicate_operating_point_invalidates_its_machine(tmp_path: Path) -> None:
    import pandas as pd

    frame = make_frame()
    write_frame(
        tmp_path / "main.csv", pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    )
    write_frame(tmp_path / "test.csv", make_frame(1, 20))
    data = DataLoader(tmp_path).load("main.csv")
    assert len(data.split_machine_ids["train"]) == 5


def test_loader_removes_only_machines_with_all_airgap_values_zero(
    tmp_path: Path,
) -> None:
    frame = make_frame(2)
    frame.loc[frame["Stator_Bore"].eq(70.0), "BMean_AirGap"] = 0.0
    partial_zero = frame["Stator_Bore"].eq(71.0)
    nonzero_index = frame.index[partial_zero][0]
    frame.loc[partial_zero, "BMean_AirGap"] = 0.0
    frame.loc[nonzero_index, "BMean_AirGap"] = 1.0

    train_path = tmp_path / "main.csv"
    write_frame(train_path, frame)
    write_frame(tmp_path / "test.csv", make_frame(1, 20))
    original_hash = file_sha256(train_path)

    data = DataLoader(tmp_path).load("main.csv")

    geometry = data.train.physical_geometry
    assert geometry is not None
    bore_index = GEOMETRY_INPUT_COLUMNS.index("Stator_Bore")
    assert geometry[:, bore_index].tolist() == [71.0]
    assert data.train.map_tensor.shape[0] == 1
    assert len(data.split_machine_ids["train"]) == 1
    assert file_sha256(train_path) == original_hash


@pytest.mark.parametrize("invalid_efficiency", [-0.1, 0.0, 100.1])
def test_loader_drops_whole_machine_for_one_invalid_efficiency_point(
    tmp_path: Path,
    invalid_efficiency: float,
) -> None:
    train = make_frame(2, 0)
    test = make_frame(2, 20)

    train.loc[train.index[0], "SystemEfficiency"] = invalid_efficiency
    test.loc[test.index[0], "SystemEfficiency"] = invalid_efficiency

    write_frame(tmp_path / "train.csv", train)
    write_frame(tmp_path / "test.csv", test)

    data = DataLoader(tmp_path).load("train.csv", ("test.csv",))
    bore_index = GEOMETRY_INPUT_COLUMNS.index("Stator_Bore")

    train_geometry = data.train.physical_geometry
    test_geometry = data.test.physical_geometry
    assert train_geometry is not None
    assert test_geometry is not None
    assert train_geometry[:, bore_index].tolist() == [71.0]
    assert test_geometry[:, bore_index].tolist() == [91.0]
    assert data.train.map_tensor.shape[0] == len(data.split_machine_ids["train"]) == 1
    assert data.test.map_tensor.shape[0] == len(data.split_machine_ids["test"]) == 1


def test_loader_rejects_test_split_without_usable_machines(
    tmp_path: Path,
) -> None:
    write_frame(tmp_path / "main.csv", make_frame(1))
    test_frame = make_frame(1, 20)
    test_frame["BMean_AirGap"] = 0.0
    write_frame(tmp_path / "test.csv", test_frame)

    with pytest.raises(ValueError, match="No usable test machines remain"):
        DataLoader(tmp_path).load("main.csv")


def test_combined_loader_keeps_autoencoder_test_csv(tmp_path: Path) -> None:
    write_frame(tmp_path / "cnn_train.csv", make_frame(1, 0))
    write_frame(tmp_path / "shared_test.csv", make_frame(1, 20))
    write_frame(tmp_path / "combined_train.csv", make_frame(1, 30))

    loader = DataLoader(tmp_path)
    cnn_data = loader.load("cnn_train.csv", ("shared_test.csv",))
    combined_data = loader.load_many(
        ("combined_train.csv",),
        excluded_test_machine_ids=cnn_data.split_machine_ids["train"],
    )

    assert combined_data.split_machine_ids["test"] == cnn_data.split_machine_ids["test"]
    assert set(combined_data.source_hashes) == {"combined_train.csv", "shared_test.csv"}


def test_final_training_subset_rescales_only_from_selected_machines(
    tmp_path: Path,
) -> None:
    from src.modules.neuronal_networks.data.training_subsets import (
        build_training_subset,
    )

    write_frame(tmp_path / "train.csv", make_frame(3))
    write_frame(tmp_path / "test.csv", make_frame(1, 20))
    data = DataLoader(tmp_path).load("train.csv")
    original_train = data.train.map_tensor.clone()
    original_test = data.test.map_tensor.clone()

    first = build_training_subset(data, torch.tensor([1]), keep_target_scaling=False)
    second = build_training_subset(
        data, torch.tensor([1, 2]), keep_target_scaling=False
    )
    fixed = build_training_subset(data, torch.tensor([1]), keep_target_scaling=True)

    assert first.split_machine_ids["train"] == second.split_machine_ids["train"][:1]
    assert second.split_machine_ids["test"] == data.split_machine_ids["test"]
    assert first.train.map_tensor.shape[0] == 1
    assert second.train.map_tensor.shape[0] == 2
    assert fixed.test is data.test
    assert fixed.target_denominator is data.target_denominator

    selected_physical = (
        original_train[1:2] * data.target_denominator + data.target_minimum
    )
    torch.testing.assert_close(
        first.target_minimum, selected_physical.amin(dim=(0, 1, 2, 3))
    )
    torch.testing.assert_close(data.train.map_tensor, original_train)
    torch.testing.assert_close(data.test.map_tensor, original_test)
    torch.testing.assert_close(
        first.test.map_tensor * first.target_denominator + first.target_minimum,
        original_test * data.target_denominator + data.target_minimum,
    )
