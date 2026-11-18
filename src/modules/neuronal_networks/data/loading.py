from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pandas.core.groupby.generic import DataFrameGroupBy
from torch import Tensor

from src.config.config_mcad_parameters import (
    AXIS_LIST,
    CSV_DECIMAL_PLACES,
    CSV_PARAMETERS,
)
from src.modules.data_management.csv_io import import_data_from_csv
from src.modules.data_management.grid_alignment import GridAligner
from src.modules.data_management.hashing import (
    file_sha256,
)
from src.modules.data_management.map_grid import MapGrid
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.features import prepare_features
from src.modules.neuronal_networks.data.identity import (
    geometry_ids,
    require_disjoint_split_ids,
)
from src.modules.neuronal_networks.data.normalization import (
    fit_map_scaling,
    normalize_geometry_,
    normalize_map_,
)
from src.modules.neuronal_networks.data.sources import (
    normalize_filenames,
    validate_source_metadata,
)
from src.modules.neuronal_networks.data.splitting import (
    split_training_validation_indices,
)
from src.modules.neuronal_networks.data.tensor_building import (
    create_machine_tensors,
    merge_machine_data,
)
from src.modules.neuronal_networks.data.tensors import (
    MachineDataTensor,
    TrainValidationTestDataTensors,
)

logger = logging.getLogger(__name__)


class DataLoader:
    def __init__(self, training_directory: Path) -> None:
        self.training_directory = training_directory

        self._set_grid(MapGrid.from_config())
        self.csv_decimal_places = CSV_DECIMAL_PLACES

    def _set_grid(self, grid: MapGrid) -> None:
        self.map_axes: dict[str, NDArray[np.float64]] = grid.axes()

        self.map_indices: dict[str, dict[float, int]] = {
            name: {value: index for index, value in enumerate(values)}
            for name, values in self.map_axes.items()
        }

        self.expected_operating_points: pd.MultiIndex = pd.MultiIndex.from_product(
            [self.map_axes[name] for name in AXIS_LIST],
            names=AXIS_LIST,
        )

    def load(
        self,
        filename: str,
        test_filenames: tuple[str, ...] = (),
    ) -> TrainValidationTestDataTensors:
        return self.load_many(
            (filename,),
            test_filenames,
        )

    def load_many(
        self,
        training_filenames: str | Sequence[str],
        test_filenames: tuple[str, ...] = (),
        *,
        excluded_test_machine_ids: Collection[str] = (),
    ) -> TrainValidationTestDataTensors:
        training_names = normalize_filenames(training_filenames)

        test_names = normalize_filenames(
            test_filenames,
            allow_empty=True,
        )

        reference = validate_source_metadata(
            self.training_directory,
            (*training_names, *test_names),
        )

        self._set_grid(MapGrid.from_payload(reference["payload"].get("map_grid")))

        precision = reference["payload"].get("float_decimal_places")

        if type(precision) is not int or not 0 <= precision <= 15:
            raise ValueError("Invalid metadata float_decimal_places.")

        self.csv_decimal_places = precision

        aligner = GridAligner(
            map_axes=self.map_axes,
            csv_decimal_places=self.csv_decimal_places,
        )

        main, main_ids, source_hashes = self._load_group(
            training_names,
            aligner,
        )

        if main is None:
            raise ValueError("No training data was loaded.")

        train_idx, val_idx = split_training_validation_indices(
            main.geometry_tensor.shape[0],
            validation_fraction=0.2,
        )

        train = MachineDataTensor(
            main.geometry_tensor[train_idx],
            main.map_tensor[train_idx],
        )

        validation = MachineDataTensor(
            main.geometry_tensor[val_idx],
            main.map_tensor[val_idx],
        )

        train_ids = tuple(main_ids[int(index)] for index in train_idx)

        validation_ids = tuple(main_ids[int(index)] for index in val_idx)

        del main, main_ids

        test, test_ids, test_hashes = self._load_group(
            test_names,
            aligner,
            excluded_machine_ids=excluded_test_machine_ids,
        )

        source_hashes.update(test_hashes)

        split_ids = {
            "train": train_ids,
            "validation": validation_ids,
            "test": test_ids,
        }

        require_disjoint_split_ids(split_ids)

        minimum, denominator = fit_map_scaling(train.map_tensor)

        for split in (train, validation, test):
            if split is not None:
                normalize_map_(
                    split.map_tensor,
                    minimum,
                    denominator,
                )

        logger.info(
            "Datasets loaded: "
            "training_files=%d test_files=%d "
            "training_machines=%d "
            "validation_machines=%d "
            "test_machines=%d",
            len(training_names),
            len(test_hashes),
            len(train_ids),
            len(validation_ids),
            len(test_ids),
        )

        return TrainValidationTestDataTensors(
            train=train,
            validation=validation,
            test=test,
            map_axes={name: axis.copy() for name, axis in self.map_axes.items()},
            target_minimum=(minimum.detach().cpu().clone()),
            target_denominator=(denominator.detach().cpu().clone()),
            split_machine_ids=split_ids,
            source_hashes=source_hashes,
        )

    def _load_group(
        self,
        filenames: tuple[str, ...],
        aligner: GridAligner,
        *,
        excluded_machine_ids: Collection[str] = (),
    ) -> tuple[
        MachineDataTensor | None,
        tuple[str, ...],
        dict[str, str],
    ]:
        if not filenames:
            return None, (), {}

        excluded_ids: frozenset[str] = frozenset(excluded_machine_ids)

        sources: list[MachineDataTensor] = []
        identities: list[str] = []
        seen: set[str] = set()
        hashes: dict[str, str] = {}

        for name in filenames:
            machines, ids, source_hash = self._load_source(
                name,
                aligner,
            )

            overlap_count: int = len(excluded_ids.intersection(ids))

            if overlap_count:
                logger.info(
                    "Excluded independent test source: "
                    "csv=%s overlapping_machines=%d "
                    "reason=used_during_autoencoder_training_or_selection",
                    name,
                    overlap_count,
                )

                del machines, ids
                continue

            if len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError(f"Duplicate machines in dataset group: {name}")

            seen.update(ids)
            identities.extend(ids)
            sources.append(machines)
            hashes[name] = source_hash

            del machines, ids

        if not sources:
            logger.info(
                "No independent test sources remain after "
                "excluding autoencoder training and validation machines."
            )

            return None, (), {}

        merged = merge_machine_data(sources)
        sources.clear()

        return (
            merged,
            tuple(identities),
            hashes,
        )

    def _load_source(
        self,
        name: str,
        aligner: GridAligner,
    ) -> tuple[MachineDataTensor, tuple[str, ...], str]:
        path: Path = self.training_directory / name
        source_hash: str = file_sha256(path)

        frame: pd.DataFrame = import_data_from_csv(path)
        self._test_columns(frame)

        frame = frame[CSV_PARAMETERS].copy()
        frame = prepare_features(frame)
        frame = aligner.align_speed_grid(frame)
        frame = aligner.align_current_density_grid(frame)
        frame = self._clean_data(frame, name)

        if frame.empty:
            raise ValueError(f"No complete reference-grid maps: {name}")

        groups: DataFrameGroupBy = self._identify_machines_in_csv(frame)
        machines: MachineDataTensor = create_machine_tensors(
            machine_groups=groups,
            map_indices=self.map_indices,
        )

        ids: tuple[str, ...] = geometry_ids(machines.geometry_tensor)
        machines.geometry_tensor = normalize_geometry_(machines.geometry_tensor)

        return machines, ids, source_hash

    @staticmethod
    def check_split_overlap(
        train_geometry: torch.Tensor,
        validation_geometry: torch.Tensor,
        test_geometry: torch.Tensor,
    ) -> None:

        def machine_keys(
            geometry: Tensor,
        ) -> set[tuple[float, ...]]:
            return {
                tuple(float(value) for value in row)
                for row in geometry.detach().cpu().tolist()
            }

        train_keys = machine_keys(train_geometry)
        validation_keys = machine_keys(validation_geometry)
        test_keys = machine_keys(test_geometry)

        if train_keys & validation_keys:
            raise ValueError("Train and validation contain the same machines")

        if test_keys & (train_keys | validation_keys):
            raise ValueError(
                "Test contains machines already used for training/selection"
            )

    @staticmethod
    def _test_columns(df: pd.DataFrame) -> None:
        missing: list[str] = [
            column for column in CSV_PARAMETERS if column not in df.columns
        ]

        if missing:
            logger.error("Missing CSV columns: %s", missing)
            raise ValueError(f"Missing CSV columns: {missing}")

    @staticmethod
    def _identify_machines_in_csv(df: pd.DataFrame) -> DataFrameGroupBy:
        _machines = df.groupby(MACHINE_DEFINITION, sort=False)
        return _machines

    def _clean_data(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        remove = []
        for geometry, frame in self._identify_machines_in_csv(df):
            points = frame[AXIS_LIST]
            if points.duplicated().any():
                remove.extend(frame.index)
                logger.warning("Duplicate operating points: %s", geometry)
                continue
            actual: pd.MultiIndex = pd.MultiIndex.from_frame(points)
            missing = self.expected_operating_points.difference(actual)
            extra = actual.difference(self.expected_operating_points)
            if len(missing) or len(extra):
                remove.extend(frame.index)
                logger.warning(
                    "Wrong map grid in %s: %s, missing=%s, extra=%s",
                    name,
                    geometry,
                    len(missing),
                    len(extra),
                )
        return df.drop(remove)
