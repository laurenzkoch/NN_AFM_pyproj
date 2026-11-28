"""Read and validate architecture JSON before allocating any networks."""

import json
from pathlib import Path

import torch

from src.config.config_mcad_parameters import AXIS_LIST
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.pointwise import POINT_FEATURE_NAMES
from src.modules.neuronal_networks.models.architecture import (
    AutoencoderArchitecture,
    ChannelArchitecture,
    FixedAutoencodersReference,
    MLPArchitecture,
    RawModelArchitecture,
    RawModelKind,
)


def _object(
    value: object,
    fields: set[str],
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("Expected a raw-model JSON object.")

    result: dict[str, object] = {}

    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("Raw-model keys must be strings.")

        result[key] = item

    if set(result) != fields:
        raise ValueError(f"Expected raw-model fields: {sorted(fields)}")

    return result


def _positive_integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("Architecture dimensions must be positive integers.")

    return value


def _dimensions(
    value: object,
    *,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError("Expected a list of architecture dimensions.")

    return tuple(_positive_integer(item) for item in value)


def _autoencoder(
    value: object,
    map_shape: tuple[int, ...],
) -> AutoencoderArchitecture:
    entry = _object(
        value,
        {
            "input_channels",
            "features",
            "latent_dim",
            "map_shape",
            "kernel_size",
        },
    )

    result = AutoencoderArchitecture(
        input_channels=_positive_integer(entry["input_channels"]),
        features=_dimensions(entry["features"]),
        latent_dim=_positive_integer(entry["latent_dim"]),
        map_shape=_dimensions(entry["map_shape"]),
        kernel_size=_positive_integer(entry["kernel_size"]),
    )

    if result.input_channels != 1 or result.map_shape != map_shape:
        raise ValueError("Raw autoencoder channel count or map shape differs.")

    if result.kernel_size % 2 == 0:
        raise ValueError("Autoencoder kernel_size must be odd.")

    if any(
        right <= left
        for left, right in zip(
            result.features,
            result.features[1:],
        )
    ):
        raise ValueError("Autoencoder features must be strictly increasing.")

    return result


def _mlp(
    value: object,
    output_dims: tuple[int, ...],
    *,
    input_count: int,
) -> MLPArchitecture:
    entry = _object(
        value,
        {
            "num_input_neurons",
            "hidden_layers",
            "output_dims",
        },
    )

    result = MLPArchitecture(
        num_input_neurons=_positive_integer(entry["num_input_neurons"]),
        hidden_layers=_dimensions(
            entry["hidden_layers"],
            allow_empty=True,
        ),
        output_dims=_dimensions(entry["output_dims"]),
    )

    if result.num_input_neurons != input_count:
        raise ValueError("Raw MLP input dimension differs from the feature schema.")

    if result.output_dims != output_dims:
        raise ValueError("Raw MLP output dimensions do not match its decoder or map.")

    return result


def _fixed_reference(
    value: object,
) -> FixedAutoencodersReference | None:
    if value is None:
        return None

    entry = _object(
        value,
        {"filename", "sha256"},
    )

    filename = entry["filename"]
    digest = entry["sha256"]

    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or Path(filename).suffix.lower() != ".pt"
    ):
        raise ValueError("The fixed CNN checkpoint must be a local .pt filename.")

    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("Invalid fixed CNN checkpoint hash.")

    return FixedAutoencodersReference(
        filename=filename,
        sha256=digest,
    )


def load_raw_model(path: Path) -> RawModelArchitecture:
    raw: object
    if path.suffix.lower() == ".pt":
        raw = torch.load(path, map_location="cpu", weights_only=True)
    else:
        with path.open(encoding="utf-8") as stream:
            raw = json.load(stream)

    payload = _object(
        raw,
        {
            "format_version",
            "artifact_kind",
            "activation",
            "model_kind",
            "feature_names",
            "channel_names",
            "axis_names",
            "map_shape",
            "channels",
            "fixed_autoencoders",
        },
    )

    if _positive_integer(payload["format_version"]) != 2:
        raise ValueError("Unsupported raw-model format version.")

    if payload["artifact_kind"] != "raw_model_architecture":
        raise ValueError("Expected a raw-model architecture file.")

    if payload["activation"] != "ReLU":
        raise ValueError("Unsupported raw-model activation.")

    pointwise: bool = payload["model_kind"] == "pointwise_surrogate"
    feature_names: tuple[str, ...] = (
        POINT_FEATURE_NAMES if pointwise else tuple(MACHINE_DEFINITION)
    )

    for name, expected in (
        ("feature_names", feature_names),
        ("channel_names", OUTPUT_NEURON_LIST),
        ("axis_names", AXIS_LIST),
    ):
        if payload[name] != list(expected):
            raise ValueError(f"Raw-model schema differs: {name}")

    kind: RawModelKind

    if payload["model_kind"] == "surrogate" or pointwise:
        kind = "surrogate"

    elif payload["model_kind"] == "autoencoders":
        kind = "autoencoders"

    else:
        raise ValueError("Unsupported raw-model kind.")

    map_shape = _dimensions(payload["map_shape"])

    if len(map_shape) != 3:
        raise ValueError("The raw-model map must have three dimensions.")

    entries = payload["channels"]

    if not isinstance(entries, list) or len(entries) != len(OUTPUT_NEURON_LIST):
        raise ValueError("Expected exactly one architecture per output channel.")

    channels: list[ChannelArchitecture] = []

    for name, raw_entry in zip(
        OUTPUT_NEURON_LIST,
        entries,
        strict=True,
    ):
        entry = _object(
            raw_entry,
            {"name", "mlp", "autoencoder"},
        )

        if entry["name"] != name:
            raise ValueError("Raw-model channel order differs.")

        if pointwise and entry["autoencoder"] is not None:
            raise ValueError(f"Pointwise raw model contains a CNN: {name}")

        cnn = (
            _autoencoder(
                entry["autoencoder"],
                map_shape,
            )
            if entry["autoencoder"] is not None
            else None
        )

        mlp: MLPArchitecture | None = None

        if kind == "autoencoders":
            if entry["mlp"] is not None or cnn is None:
                raise ValueError("An autoencoder collection requires only CNN entries.")

        else:
            output_dims: tuple[int, ...] = (*map_shape, 1)

            if pointwise:
                output_dims = (1,)
            elif cnn is not None:
                output_dims = (cnn.latent_dim,)

            mlp = _mlp(
                entry["mlp"],
                output_dims,
                input_count=len(feature_names),
            )

        channels.append(
            ChannelArchitecture(
                name=name,
                mlp=mlp,
                autoencoder=cnn,
            )
        )

    if (
        kind == "surrogate"
        and len({channel.autoencoder is not None for channel in channels}) != 1
    ):
        raise ValueError("Every surrogate channel must use the same decoder mode.")

    reference = _fixed_reference(payload["fixed_autoencoders"])

    needs_fixed = kind == "surrogate" and channels[0].autoencoder is not None

    if needs_fixed != (reference is not None):
        raise ValueError(
            "A combined raw model must include its trained CNN checkpoint."
        )

    return RawModelArchitecture(
        model_kind=kind,
        map_shape=map_shape,
        channels=tuple(channels),
        fixed_autoencoders=reference,
        pointwise=pointwise,
    )
