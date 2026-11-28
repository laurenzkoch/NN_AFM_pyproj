"""Export model architecture without weights or fitted normalization values."""

import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import torch
from torch import nn

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.data_management.hashing import file_sha256
from src.modules.data_management.json_types import JSONValue
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.pointwise import POINT_FEATURE_NAMES
from src.modules.neuronal_networks.data.tensors import (
    TrainTestDataTensors,
)
from src.modules.neuronal_networks.model_data_io.autoencoder_io import (
    save_autoencoders,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.surrogate import (
    SurrogateModel,
)

logger = logging.getLogger(__name__)


def _dimensions(values: tuple[int, ...]) -> list[JSONValue]:
    return list[JSONValue](values)


def _check_modules(model: nn.Module) -> None:
    supported: tuple[type[nn.Module], ...] = (
        nn.Sequential,
        nn.Linear,
        nn.Conv3d,
        nn.ReLU,
    )

    for module in tuple(model.modules())[1:]:
        if type(module) not in supported:
            raise ValueError(f"Unsupported raw-model module: {type(module).__name__}")


def _mlp_description(
    model: MLP,
) -> dict[str, JSONValue]:
    _check_modules(model)

    return {
        "num_input_neurons": model.num_input_neurons,
        "hidden_layers": _dimensions(model.hidden_layer_neurons),
        "output_dims": _dimensions(model.output_dims),
    }


def _autoencoder_description(
    model: Conv3dAutoencoder,
) -> dict[str, JSONValue]:
    _check_modules(model)

    return {
        "input_channels": model.input_channels,
        "features": _dimensions(model.features),
        "latent_dim": model.latent_dim,
        "map_shape": _dimensions(model.map_shape),
        "kernel_size": model.kernel_size,
    }


def _describe_model(
    model: SurrogateModel | AutoencoderCollection,
    data: TrainTestDataTensors,
) -> dict[str, JSONValue]:
    channels: list[JSONValue] = []

    pointwise: bool = isinstance(model, SurrogateModel) and model.pointwise
    feature_names: list[JSONValue] = []
    feature_names.extend(POINT_FEATURE_NAMES if pointwise else MACHINE_DEFINITION)

    if isinstance(model, AutoencoderCollection):
        for name, autoencoder in zip(
            OUTPUT_NEURON_LIST,
            model.autoencoders,
            strict=True,
        ):
            channels.append(
                {
                    "name": name,
                    "mlp": None,
                    "autoencoder": (_autoencoder_description(autoencoder)),
                }
            )

        model_kind: str = "autoencoders"

    else:
        for name, part in zip(
            OUTPUT_NEURON_LIST,
            model.submodels,
            strict=True,
        ):
            channels.append(
                {
                    "name": name,
                    "mlp": _mlp_description(part.mlp),
                    "autoencoder": (
                        _autoencoder_description(part.cnn_autoencoder)
                        if part.cnn_autoencoder is not None
                        else None
                    ),
                }
            )

        model_kind = "pointwise_surrogate" if pointwise else "surrogate"

    return {
        "format_version": 2,
        "fixed_autoencoders": None,
        "artifact_kind": "raw_model_architecture",
        "activation": "ReLU",
        "model_kind": model_kind,
        "feature_names": feature_names,
        "channel_names": [name for name in OUTPUT_NEURON_LIST],
        "axis_names": [name for name in AXIS_LIST],
        "map_shape": _dimensions(tuple(data.train.map_tensor.shape[1:-1])),
        "channels": channels,
    }


def save_raw_model(
    *,
    path: Path,
    model: SurrogateModel | AutoencoderCollection,
    data: TrainTestDataTensors,
    autoencoders: AutoencoderCollection | None = None,
    seed: int = 42,
) -> None:
    payload: dict[str, JSONValue] = _describe_model(
        model,
        data,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    fixed_path: Path | None = None

    needs_fixed = isinstance(model, SurrogateModel) and any(
        part.cnn_autoencoder is not None for part in model.submodels
    )

    if needs_fixed != (autoencoders is not None):
        raise ValueError("Combined raw export requires the trained CNN collection.")

    try:
        if autoencoders is not None:
            autoencoders.validate_compatible(data)

            checkpoint_path: Path = path.parent / f"RawAutoencoders_{uuid4().hex}.pt"

            fixed_path = checkpoint_path

            save_autoencoders(
                path=checkpoint_path,
                collection=autoencoders,
                metrics={"artifact_role": ("fixed_autoencoders_for_raw_model")},
                seed=seed,
                copy_tensors=False,
            )

            payload["fixed_autoencoders"] = {
                "filename": checkpoint_path.name,
                "sha256": file_sha256(checkpoint_path),
            }

        with NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)

        if path.suffix.lower() == ".pt":
            torch.save(payload, temporary_path)
        else:
            with temporary_path.open("w", encoding="utf-8") as stream:
                json.dump(
                    payload,
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")

        os.replace(temporary_path, path)

    except BaseException:
        if fixed_path is not None:
            fixed_path.unlink(missing_ok=True)
        raise

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    logger.info(
        "Raw model saved: %s fixed_autoencoders=%s",
        path,
        fixed_path,
    )
