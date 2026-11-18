import copy
import logging
from collections.abc import Callable

from src.config.config_mcad_parameters import (
    AXIS_LIST,
)
from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.mlp import MLP
from src.modules.neuronal_networks.training.losses import TargetScale
from src.modules.neuronal_networks.training.resources import (
    release_training_resources,
)
from src.modules.neuronal_networks.training.trainer import NNTrainer
from src.modules.runtime.cancellation import CancellationToken

logger = logging.getLogger(__name__)


class AutoencoderCollectionTrainer:
    def __init__(self, nn_trainer: NNTrainer) -> None:
        self.nn_trainer: NNTrainer = nn_trainer

    def fit(
        self,
        autoencoders: tuple[Conv3dAutoencoder, ...],
        data: TrainValidationTestDataTensors,
        *,
        copy_models: bool = True,
        on_channel_complete: Callable[[int], None] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AutoencoderCollection:

        if cancellation is not None:
            cancellation.raise_if_requested()

        channel_count: int = len(OUTPUT_NEURON_LIST)

        if len(autoencoders) != channel_count:
            raise ValueError("Exactly one autoencoder per output channel is required.")

        for split_name, split in (
            ("train", data.train),
            ("validation", data.validation),
        ):
            if (
                split.map_tensor.ndim != 5
                or split.map_tensor.shape[-1] != channel_count
                or split.map_tensor.shape[0] == 0
            ):
                raise ValueError(f"Invalid autoencoder training data: {split_name}")

        if data.train.map_tensor.shape[1:] != data.validation.map_tensor.shape[1:]:
            raise ValueError("Training and validation map dimensions must match.")

        prepared_autoencoders: tuple[Conv3dAutoencoder, ...] = (
            tuple(copy.deepcopy(autoencoder) for autoencoder in autoencoders)
            if copy_models
            else autoencoders
        )

        collection: AutoencoderCollection = AutoencoderCollection(
            autoencoders=prepared_autoencoders,
            map_axes={
                name: tuple(float(value) for value in data.map_axes[name])
                for name in AXIS_LIST
            },
            target_minimum=data.target_minimum.detach().cpu().clone(),
            target_denominator=(data.target_denominator.detach().cpu().clone()),
            split_machine_ids={
                name: tuple(machine_ids)
                for name, machine_ids in data.split_machine_ids.items()
            },
            source_hashes=dict(data.source_hashes),
        )

        collection.validate_compatible(data)

        expected_shape: tuple[int, ...] = tuple(data.train.map_tensor.shape[1:-1])

        for channel_name, autoencoder in zip(
            OUTPUT_NEURON_LIST,
            collection.autoencoders,
            strict=True,
        ):
            if tuple(autoencoder.map_shape) != expected_shape:
                raise ValueError(
                    f"Autoencoder dimensions differ from the data: {channel_name}"
                )

        for channel_index, channel_name in enumerate(OUTPUT_NEURON_LIST):
            if cancellation is not None:
                cancellation.raise_if_requested()

            autoencoder: Conv3dAutoencoder = collection.autoencoders[channel_index]
            autoencoder.requires_grad_(True)

            logger.info(
                "Training autoencoder channel %s (%d/%d), features=%s, latent_dim=%d",
                channel_name,
                channel_index + 1,
                channel_count,
                autoencoder.features,
                autoencoder.latent_dim,
            )

            try:
                trained_network: MLP | Conv3dAutoencoder = self.nn_trainer.start(
                    neuronal_network=autoencoder,
                    train_data=data.train.select_channel(channel_index),
                    validation_data=data.validation.select_channel(channel_index),
                    trained_autoencoder=None,
                    target_scale=TargetScale.from_channel(
                        data.target_minimum,
                        data.target_denominator,
                        channel_index,
                    ),
                    cancellation=cancellation,
                )
            finally:
                release_training_resources(self.nn_trainer)

            if not isinstance(trained_network, Conv3dAutoencoder):
                raise TypeError("Autoencoder training must return a Conv3dAutoencoder.")

            if trained_network is not autoencoder:
                raise RuntimeError("NNTrainer unexpectedly returned a different model.")

            if on_channel_complete is not None:
                on_channel_complete(channel_index)

        if cancellation is not None:
            cancellation.raise_if_requested()

        collection.freeze()

        logger.info(
            "Completed autoencoder training for %d channels",
            channel_count,
        )
        return collection
