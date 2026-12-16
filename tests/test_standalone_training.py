from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import pytest
import torch

from src.config import config_logging
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.training_settings import (
    RawTrainingSettings,
    TrainingSettings,
)
from src.modules.application import training_run
from src.modules.gui import userinterface
from src.modules.neuronal_networks.data.pointwise import POINT_FEATURE_NAMES
from src.modules.neuronal_networks.data.tensors import (
    TrainTestDataTensors,
)
from src.modules.neuronal_networks.model_data_io import (
    model_paths,
)
from src.modules.neuronal_networks.model_data_io.raw_model_export import (
    save_raw_model,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.surrogate import (
    SubSurrogateModel,
    SurrogateModel,
)
from tests.conftest import make_frame, write_frame
from tests.test_models import make_model
from tests.test_raw_models import combined_model


def patch_module_value(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    name: str,
    value: object,
) -> None:
    namespace: dict[str, object] = vars(module)

    if name not in namespace:
        raise AttributeError(f"Unknown module value: {module.__name__}.{name}")

    monkeypatch.setitem(
        namespace,
        name,
        value,
    )


class HeadlessUI:
    instances: ClassVar[list[HeadlessUI]] = []

    def __init__(
        self,
        *,
        max_value: int,
        title: str,
        overall_max_value: int | None,
        on_cancel: Callable[[], None],
    ) -> None:
        self.close_requested = False
        self.finished = False
        self.destroyed = False

        self.callbacks: deque[Callable[[], None]] = deque()

        self.updates: list[tuple[int, str]] = []

        self.on_cancel = on_cancel
        self.instances.append(self)

    def run_ui(self) -> None:
        deadline = time.monotonic() + 45

        while not self.finished:
            if time.monotonic() >= deadline:
                raise TimeoutError("Headless training exceeded its test timeout.")

            if self.callbacks:
                self.callbacks.popleft()()

            time.sleep(0.001)

    def schedule(
        self,
        delay_ms: int,
        callback: Callable[[], None],
    ) -> None:
        self.callbacks.append(callback)

    def update_ui(
        self,
        text: str,
        _value: int,
        *,
        max_steps: int | None = None,
        overall_value: int | None = None,
    ) -> None:
        self.updates.append((_value, text))

    def mark_finished(self) -> None:
        self.finished = True

    def destroy(self) -> None:
        self.destroyed = True


@pytest.mark.training
@pytest.mark.parametrize(
    "kind",
    [
        "direct",
        "pointwise",
        "autoencoders",
        "combined",
    ],
)
def test_complete_standalone_training_without_gui_or_motorcad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tensor_data: TrainTestDataTensors,
    combined_tensor_data: TrainTestDataTensors,
    trained_cnns: AutoencoderCollection,
    kind: str,
) -> None:
    training_directory = tmp_path / "training"
    training_directory.mkdir()

    write_frame(
        training_directory / "first.csv",
        make_frame(3),
    )
    write_frame(
        training_directory / "second.csv",
        make_frame(3, 3),
    )
    write_frame(
        training_directory / "test.csv",
        make_frame(1, 20),
    )

    zero_field = make_frame(1, 30)
    zero_field["BMean_AirGap"] = 0.0
    write_frame(training_directory / "zero_field.csv", zero_field)

    raw_path = tmp_path / "raw" / "RawModel.json"

    source: SurrogateModel | AutoencoderCollection

    if kind == "autoencoders":
        source = trained_cnns

    elif kind == "combined":
        source = combined_model(trained_cnns)

    elif kind == "pointwise":
        source = SurrogateModel(
            [
                SubSurrogateModel(
                    mlp=MLP(
                        num_input_neurons=len(POINT_FEATURE_NAMES),
                        output_dims=(1,),
                        hidden_layer_neurons=(4,),
                    )
                )
                for _ in OUTPUT_NEURON_LIST
            ],
            pointwise=True,
        )

    else:
        source = make_model()

    save_raw_model(
        path=raw_path,
        model=source,
        data=combined_tensor_data if kind == "combined" else tensor_data,
        autoencoders=(trained_cnns if kind == "combined" else None),
    )

    patch_module_value(
        monkeypatch,
        training_run,
        "PATH_TRAINING_DATA",
        training_directory,
    )

    patch_module_value(
        monkeypatch,
        model_paths,
        "PATH_DATA_TRAINED_NN",
        tmp_path / "models",
    )

    patch_module_value(
        monkeypatch,
        config_logging,
        "PATH_LOGS",
        tmp_path / "logs",
    )

    patch_module_value(
        monkeypatch,
        training_run,
        "configure_application_logging",
        lambda: None,
    )
    monkeypatch.setattr(
        userinterface,
        "MyUserInterface",
        HeadlessUI,
    )

    HeadlessUI.instances.clear()

    training_run.run_training(
        RawTrainingSettings(
            raw_model=raw_path,
            training_csvs=(
                "first.csv",
                "second.csv",
            ),
            test_csvs=("test.csv",),
            create_reports=False,
            training=TrainingSettings(
                num_epochs=2,
                patience=1,
            ),
        ),
        argv=[],
    )

    filename = (
        "AutoencoderCollection.pt" if kind == "autoencoders" else "SurrogateModel.pt"
    )

    outputs = list((tmp_path / "models").rglob(filename))

    assert len(outputs) == 1

    checkpoint = torch.load(
        outputs[0],
        weights_only=True,
    )

    if kind == "pointwise":
        assert outputs[0].parent.parent.name == "Reference_model_pointwise"
        assert checkpoint["model_type"] == "pointwise_surrogate_model"
        assert checkpoint["feature_names"] == list(POINT_FEATURE_NAMES)

        for part in checkpoint["submodels"]:
            assert part["mlp"]["num_input_neurons"] == 17
            assert part["mlp"]["output_dims"] == (1,)

    assert checkpoint["metrics"]["training_csvs"] == [
        "first.csv",
        "second.csv",
    ]
    assert checkpoint["metrics"]["test_csvs"] == [
        "test.csv",
    ]
    assert set(checkpoint["source_hashes"]) == {
        "first.csv",
        "second.csv",
        "test.csv",
    }

    evaluation = torch.load(
        outputs[0].with_name("evaluation.pt"),
        weights_only=True,
    )

    assert evaluation["channel_names"] == list(OUTPUT_NEURON_LIST)
    assert set(evaluation["splits"]) == {
        "train",
        "test",
    }

    assert math.isfinite(evaluation["splits"]["test"]["metrics"]["mse_normalized"])

    ui = HeadlessUI.instances[-1]

    assert ui.finished
    assert ui.destroyed

    assert ui.updates[-1][0] == len(OUTPUT_NEURON_LIST)
    assert "Estimated time remaining:" in ui.updates[-1][1]


def test_training_cli_selection_overrides_settings(
    tmp_path: Path,
) -> None:
    args, filenames, test_filenames = training_run._parse_arguments(
        RawTrainingSettings(
            raw_model=tmp_path / "RawModel.json",
            training_csvs=("old.csv",),
            test_csvs=("old_test.csv",),
        ),
        [
            "--csv",
            "first.csv",
            "--csv",
            "second.csv",
            "--no-reports",
            "--test-csv",
            "test_a.csv",
            "test_b.csv",
        ],
    )

    assert filenames == (
        "first.csv",
        "second.csv",
    )
    assert not args.create_reports
    assert test_filenames == ("test_a.csv", "test_b.csv")


def test_gui_failure_requests_cancellation_and_keeps_original_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tensor_data: TrainTestDataTensors,
) -> None:
    from src.modules.neuronal_networks.model_data_io.raw_model_loading import (
        load_raw_model,
    )
    from src.modules.neuronal_networks.training.raw_training_pipeline import (
        RawTrainingPipeline,
    )
    from src.modules.neuronal_networks.training.trainer import (
        NNTrainer,
    )

    class BrokenUI(HeadlessUI):
        def run_ui(self) -> None:
            raise RuntimeError("GUI event loop failed")

    raw_path = tmp_path / "RawModel.json"

    save_raw_model(
        path=raw_path,
        model=make_model(),
        data=tensor_data,
    )

    patch_module_value(
        monkeypatch,
        config_logging,
        "PATH_LOGS",
        tmp_path / "logs",
    )

    pipeline = RawTrainingPipeline(
        architecture=load_raw_model(raw_path),
        data=tensor_data,
        trainer=NNTrainer(
            num_epochs=200,
            patience=200,
        ),
        seed=42,
        ui_factory=BrokenUI,
    )

    with pytest.raises(
        RuntimeError,
        match="GUI event loop failed",
    ):
        pipeline.start()

    assert pipeline.cancellation.is_requested()
    assert pipeline.service_thread is not None
    assert not pipeline.service_thread.is_alive()
    assert pipeline._queues_closed
    assert HeadlessUI.instances[-1].destroyed
