"""Describe an optimization experiment and its implementation identity."""

import hashlib
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version

import torch

from src.config.config_nn_parameters import OUTPUT_NEURON_LIST
from src.config.config_paths import PATH_DATA
from src.modules.data_management.hashing import (
    canonical_hash,
    file_sha256,
)
from src.modules.geometry.feature_schema import MACHINE_DEFINITION
from src.modules.neuronal_networks.data.pointwise import POINT_FEATURE_NAMES
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.models.autoencoder import (
    Conv3dAutoencoder,
)
from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkSearchSpace,
    NetworkType,
)
from src.modules.neuronal_networks.training.losses import RELATIVE_ERROR_MIN_DENOMINATOR
from src.modules.neuronal_networks.training.trainer import NNTrainer


@dataclass(frozen=True, slots=True)
class ExperimentConfigBuilder:
    data: TrainValidationTestDataTensors
    trainer: NNTrainer
    network_type: NetworkType
    channel_index: int
    search_space: NetworkSearchSpace
    num_workers: int
    seed: int
    trained_autoencoder: Conv3dAutoencoder | None = None
    point_batch_size: int | None = None

    def _autoencoder_config(self) -> dict[str, object] | None:
        autoencoder: Conv3dAutoencoder | None = self.trained_autoencoder

        if autoencoder is None:
            return None

        digest = hashlib.sha256()
        state: dict[str, torch.Tensor] = dict(autoencoder.state_dict())

        for name, value in sorted(state.items()):
            tensor: torch.Tensor = value.detach().cpu().contiguous()

            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"The supplied CNN contains non-finite values: {name}")

            descriptor: dict[str, object] = {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            }

            digest.update(canonical_hash(descriptor).encode("ascii"))
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))

        config: dict[str, object] = {
            "input_channels": autoencoder.input_channels,
            "features": list(autoencoder.features),
            "latent_dim": autoencoder.latent_dim,
            "map_shape": list(autoencoder.map_shape),
            "kernel_size": autoencoder.kernel_size,
            "structure": repr(autoencoder),
            "state_sha256": digest.hexdigest(),
        }

        return config

    def build(self) -> dict[str, object]:
        root = PATH_DATA.parent

        relevant_sources: tuple[str, ...] = (
            "src/config/config_mcad_parameters.py",
            "src/config/config_nn_parameters.py",
            "src/modules/neuronal_networks/data/loading.py",
            "src/modules/neuronal_networks/data/features.py",
            "src/modules/neuronal_networks/data/sources.py",
            "src/modules/neuronal_networks/data/tensors.py",
            "src/modules/neuronal_networks/data/tensor_building.py",
            "src/modules/neuronal_networks/data/normalization.py",
            "src/modules/neuronal_networks/data/splitting.py",
            "src/modules/data_management/grid_alignment.py",
            "src/modules/data_management/hashing.py",
            "src/modules/neuronal_networks/data/identity.py",
            "src/modules/neuronal_networks/optimization/validation.py",
            "src/modules/neuronal_networks/training/trainer.py",
            "src/modules/neuronal_networks/training/losses.py",
            "src/modules/neuronal_networks/training/monitoring.py",
            "src/modules/neuronal_networks/training/resources.py",
            "src/modules/neuronal_networks/training/surrogate.py",
            "src/modules/neuronal_networks/training/autoencoder_collection.py",
            "src/modules/neuronal_networks/models/surrogate.py",
            "src/modules/neuronal_networks/models/channel_output.py",
            "src/modules/neuronal_networks/models/autoencoder_collection.py",
            "src/modules/neuronal_networks/models/mlp.py",
            "src/modules/neuronal_networks/models/autoencoder.py",
            "src/modules/neuronal_networks/optimization/experiment_config.py",
            "src/modules/neuronal_networks/optimization/optimization_types.py",
            "src/modules/neuronal_networks/optimization/optimizer.py",
            "src/modules/neuronal_networks/optimization/optimization_service.py",
            "src/modules/neuronal_networks/optimization/objective.py",
            "src/modules/neuronal_networks/optimization/search_worker.py",
            "src/modules/neuronal_networks/optimization/worker_runner.py",
            "src/modules/neuronal_networks/optimization/trial_budget.py",
            "src/modules/neuronal_networks/optimization/study_resume.py",
        )

        map_shape: tuple[int, ...] = tuple(self.data.train.map_tensor.shape[1:-1])

        mlp_output_dims: tuple[int, ...] | None = None

        if self.network_type == "MLP":
            mlp_output_dims = (
                (*map_shape, 1)
                if self.trained_autoencoder is None
                else (self.trained_autoencoder.latent_dim,)
            )

        feature_names: list[str] = list(MACHINE_DEFINITION)
        pointwise_settings: dict[str, object] = {}
        loss_scope: str = (
            "small_map" if self.trained_autoencoder is not None else "full_map"
        )

        if self.point_batch_size is not None:
            feature_names = list(POINT_FEATURE_NAMES)
            mlp_output_dims = (1,)
            loss_scope = "all_operating_points"
            pointwise_settings["point_batch_size"] = self.point_batch_size
            relevant_sources += ("src/modules/neuronal_networks/data/pointwise.py",)

        return {
            "version": 2,
            "sources": self.data.source_hashes,
            "split_ids": self.data.split_machine_ids,
            "map_axes": {
                name: values.tolist() for name, values in self.data.map_axes.items()
            },
            "target_minimum": self.data.target_minimum.tolist(),
            "target_denominator": self.data.target_denominator.tolist(),
            "feature_names": feature_names,
            "channel_names": list(OUTPUT_NEURON_LIST),
            "network": {
                "type": self.network_type,
                "channel_index": self.channel_index,
                "channel_name": OUTPUT_NEURON_LIST[self.channel_index],
                "map_shape": list(map_shape),
                "mlp_output_dims": (
                    list(mlp_output_dims) if mlp_output_dims is not None else None
                ),
                "fixed_autoencoder": self._autoencoder_config(),
            },
            "workers": self.num_workers,
            "training": {
                "learning_rate": self.trainer.learning_rate,
                "weight_decay": self.trainer.weight_decay,
                "epochs": self.trainer.num_epochs,
                "patience": self.trainer.patience,
                "loss_scope": loss_scope,
                "loss_function": self.trainer.loss_function,
                "relative_min_denominator": (
                    RELATIVE_ERROR_MIN_DENOMINATOR
                    if self.trainer.loss_function == "relative_squared"
                    else None
                ),
                **pointwise_settings,
            },
            "search": asdict(self.search_space),
            "seed": self.seed,
            "python": list(sys.version_info[:3]),
            "package_versions": {
                name: version(name) for name in ("torch", "optuna", "numpy", "pandas")
            },
            "implementation": {
                name: file_sha256(root / name) for name in relevant_sources
            },
        }
