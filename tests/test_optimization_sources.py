from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.modules.data_management.hashing import canonical_hash
from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    metadata_path,
    write_metadata,
)
from src.modules.neuronal_networks.data.loading import DataLoader
from src.modules.neuronal_networks.data.sources import (
    normalize_filenames,
    select_dataset_sources,
)
from tests.conftest import make_frame, write_frame


def test_explicit_test_csvs_ignore_unselected_files(tmp_path: Path) -> None:
    write_frame(tmp_path / "train.csv", make_frame(1, 0))
    write_frame(tmp_path / "test.csv", make_frame(1, 20))

    (tmp_path / "ignored.csv").write_text(
        "CSV ohne Metadaten\n",
        encoding="utf-8",
    )

    sources = select_dataset_sources(
        tmp_path,
        training_filenames=("train.csv",),
        test_filenames=("test.csv",),
    )

    assert sources.training == ("train.csv",)
    assert sources.test == ("test.csv",)


def test_training_files_are_merged_without_splitting(
    tmp_path: Path,
) -> None:
    first = make_frame(3, 0)
    second = make_frame(3, 3)

    write_frame(tmp_path / "first.csv", first)
    write_frame(tmp_path / "second.csv", second)
    write_frame(
        tmp_path / "test.csv",
        make_frame(2, 20),
    )

    sources = select_dataset_sources(
        tmp_path,
        ["first.csv", "second.csv"],
    )

    assert sources.training == (
        "first.csv",
        "second.csv",
    )
    assert sources.test == ("test.csv",)

    data = DataLoader(tmp_path).load_many(
        sources.training,
        sources.test,
    )

    assert data.train.geometry_tensor.shape[0] == 6

    assert data.test is not None
    assert data.test.geometry_tensor.shape[0] == 2

    assert set(data.source_hashes) == {
        "first.csv",
        "second.csv",
        "test.csv",
    }

    reference_directory = tmp_path / "reference"
    reference_directory.mkdir()

    write_frame(
        reference_directory / "combined.csv",
        pd.concat(
            [first, second],
            ignore_index=True,
        ),
    )

    write_frame(reference_directory / "test.csv", make_frame(2, 20))
    reference = DataLoader(reference_directory).load("combined.csv")

    for actual_split, expected_split in (
        (data.train, reference.train),
        (data.test, reference.test),
    ):
        torch.testing.assert_close(
            actual_split.geometry_tensor,
            expected_split.geometry_tensor,
        )
        torch.testing.assert_close(
            actual_split.map_tensor,
            expected_split.map_tensor,
        )

    assert data.split_machine_ids["train"] == reference.split_machine_ids["train"]
    assert data.split_machine_ids["test"] == reference.split_machine_ids["test"]

    torch.testing.assert_close(
        data.target_minimum,
        reference.target_minimum,
    )
    torch.testing.assert_close(
        data.target_denominator,
        reference.target_denominator,
    )


@pytest.mark.parametrize(
    "field",
    [
        "shaft_speed_norm",
        "q_current_density",
        "d_current_density",
        "map_size",
    ],
)
def test_discovery_rejects_incompatible_test_metadata(
    tmp_path: Path,
    metadata: SimulationMetadata,
    field: str,
) -> None:
    write_frame(
        tmp_path / "main.csv",
        make_frame(),
    )

    different = tmp_path / "different.csv"

    write_frame(
        different,
        make_frame(1, 20),
    )

    changed: SimulationMetadata = deepcopy(metadata)
    grid = changed["payload"]["map_grid"]

    if field == "map_size":
        grid["map_size"][0] = 6
    elif field == "shaft_speed_norm":
        grid["shaft_speed_norm"][0] = 0.1
    elif field == "q_current_density":
        grid["q_current_density"][0] = 2.0
    else:
        grid["d_current_density"][0] = -9.0

    changed["fingerprint"] = canonical_hash(changed["payload"])

    write_metadata(different, changed)

    with pytest.raises(
        ValueError,
        match="different.csv",
    ):
        select_dataset_sources(
            tmp_path,
            "main.csv",
        )


@pytest.mark.parametrize(
    "problem",
    ["missing", "corrupt"],
)
def test_discovery_rejects_invalid_metadata(
    tmp_path: Path,
    problem: str,
) -> None:
    write_frame(
        tmp_path / "main.csv",
        make_frame(),
    )

    bad = tmp_path / "bad.csv"

    write_frame(
        bad,
        make_frame(1, 20),
    )

    if problem == "missing":
        metadata_path(bad).unlink()
    else:
        metadata_path(bad).write_text(
            "{}",
            encoding="utf-8",
        )

    with pytest.raises(
        ValueError,
        match="bad.csv",
    ):
        select_dataset_sources(
            tmp_path,
            "main.csv",
        )


def test_duplicate_training_machines_are_rejected(
    tmp_path: Path,
) -> None:
    write_frame(
        tmp_path / "first.csv",
        make_frame(3),
    )
    write_frame(
        tmp_path / "second.csv",
        make_frame(3),
    )

    write_frame(tmp_path / "test.csv", make_frame(1, 20))

    with pytest.raises(
        ValueError,
        match="Duplicate machines",
    ):
        DataLoader(tmp_path).load_many(("first.csv", "second.csv"))


def test_discovery_requires_at_least_one_test_csv(
    tmp_path: Path,
) -> None:
    write_frame(
        tmp_path / "first.csv",
        make_frame(3),
    )
    write_frame(
        tmp_path / "second.csv",
        make_frame(3, 3),
    )

    with pytest.raises(ValueError, match="No test CSV found"):
        select_dataset_sources(
            tmp_path,
            ("first.csv", "second.csv"),
        )


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("a.csv", "A.csv"),
        "../a.csv",
        "sub\\a.csv",
        "a.txt",
    ],
)
def test_invalid_source_names_are_rejected(
    names: str | tuple[str, ...],
) -> None:
    with pytest.raises(ValueError):
        normalize_filenames(names)
