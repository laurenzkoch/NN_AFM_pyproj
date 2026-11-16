"""Load the trained CNN collection belonging to a combined raw model."""

from pathlib import Path

from src.modules.data_management.hashing import file_sha256
from src.modules.neuronal_networks.model_data_io.autoencoder_io import (
    load_autoencoders,
)
from src.modules.neuronal_networks.models.architecture import (
    AutoencoderArchitecture,
    RawModelArchitecture,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)


def load_fixed_autoencoders(
    raw_model_path: Path,
    architecture: RawModelArchitecture,
) -> AutoencoderCollection | None:
    reference = architecture.fixed_autoencoders

    if reference is None:
        return None

    directory = raw_model_path.parent.resolve()

    checkpoint_path = (directory / reference.filename).resolve()

    if checkpoint_path.parent != directory:
        raise ValueError(
            "The fixed CNN checkpoint must be inside the raw-model folder."
        )

    if file_sha256(checkpoint_path) != reference.sha256:
        raise ValueError("The fixed CNN checkpoint hash differs.")

    collection, checkpoint = load_autoencoders(checkpoint_path)

    del checkpoint

    for channel, model in zip(
        architecture.channels,
        collection.autoencoders,
        strict=True,
    ):
        actual = AutoencoderArchitecture(
            input_channels=model.input_channels,
            features=tuple(model.features),
            latent_dim=model.latent_dim,
            map_shape=tuple(model.map_shape),
            kernel_size=model.kernel_size,
        )

        if actual != channel.autoencoder:
            raise ValueError(f"Fixed CNN architecture differs: {channel.name}")

        model.eval()
        model.requires_grad_(False)

        for parameter in model.parameters():
            parameter.grad = None

    return collection
