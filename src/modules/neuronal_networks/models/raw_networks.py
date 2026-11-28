"""Create freshly initialized networks from a validated architecture."""

from dataclasses import dataclass

import torch

from src.modules.neuronal_networks.models.architecture import (
    RawModelArchitecture,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.models.surrogate import (
    SubSurrogateModel,
    SurrogateModel,
)


@dataclass(frozen=True, slots=True)
class RawNetworks:
    surrogate: SurrogateModel | None
    autoencoders: tuple[Conv3dAutoencoder, ...]
    fixed_autoencoders: AutoencoderCollection | None = None


def create_raw_networks(
    architecture: RawModelArchitecture,
    *,
    seed: int,
    fixed_autoencoders: AutoencoderCollection | None = None,
    channel_seeds: tuple[int, ...] | None = None,
) -> RawNetworks:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("The initialization seed must be an integer in [0, 2**32).")

    needs_fixed = architecture.fixed_autoencoders is not None

    if needs_fixed != (fixed_autoencoders is not None):
        raise ValueError("Supply the trained CNN collection for a combined raw model.")

    if fixed_autoencoders is not None:
        for model in fixed_autoencoders.autoencoders:
            model.eval()
            model.requires_grad_(False)

    parts: list[SubSurrogateModel] = []
    autoencoders: list[Conv3dAutoencoder] = []

    if channel_seeds is not None and len(channel_seeds) != len(architecture.channels):
        raise ValueError("Expected one initialization seed per channel.")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)

        for index, channel in enumerate(architecture.channels):
            if channel_seeds is not None:
                torch.manual_seed(channel_seeds[index])

            cnn = channel.autoencoder

            if cnn is not None and architecture.model_kind == "autoencoders":
                autoencoders.append(
                    Conv3dAutoencoder(
                        input_channels=cnn.input_channels,
                        features=cnn.features,
                        latent_dim=cnn.latent_dim,
                        map_shape=cnn.map_shape,
                        kernel_size=cnn.kernel_size,
                    )
                )

            mlp = channel.mlp

            if mlp is not None:
                parts.append(
                    SubSurrogateModel(
                        MLP(
                            num_input_neurons=(mlp.num_input_neurons),
                            hidden_layer_neurons=(mlp.hidden_layers),
                            output_dims=mlp.output_dims,
                        )
                    )
                )

    return RawNetworks(
        surrogate=(
            SurrogateModel(parts, pointwise=architecture.pointwise) if parts else None
        ),
        autoencoders=tuple(autoencoders),
        fixed_autoencoders=fixed_autoencoders,
    )
