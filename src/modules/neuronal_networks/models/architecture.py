"""Immutable architecture descriptions without weights or training data."""

from dataclasses import dataclass
from typing import Literal

type RawModelKind = Literal["surrogate", "autoencoders"]


@dataclass(frozen=True, slots=True)
class MLPArchitecture:
    num_input_neurons: int
    hidden_layers: tuple[int, ...]
    output_dims: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AutoencoderArchitecture:
    input_channels: int
    features: tuple[int, ...]
    latent_dim: int
    map_shape: tuple[int, ...]
    kernel_size: int


@dataclass(frozen=True, slots=True)
class ChannelArchitecture:
    name: str
    mlp: MLPArchitecture | None
    autoencoder: AutoencoderArchitecture | None


@dataclass(frozen=True, slots=True)
class FixedAutoencodersReference:
    filename: str
    sha256: str


@dataclass(frozen=True, slots=True)
class RawModelArchitecture:
    model_kind: RawModelKind
    map_shape: tuple[int, ...]
    channels: tuple[ChannelArchitecture, ...]
    fixed_autoencoders: FixedAutoencodersReference | None = None
    pointwise: bool = False
