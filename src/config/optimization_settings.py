"""User-editable settings for optimization and final training."""

from dataclasses import dataclass, field
from pathlib import Path

from src.modules.neuronal_networks.optimization.optimization_types import (
    NetworkType,
)


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    learning_rate: float = 1e-3
    weight_decay: float = 0
    num_epochs: int = 2000
    patience: int = 50


@dataclass(frozen=True, slots=True)
class OptimizationSettings:
    training_csv: str = ""
    network_type: NetworkType = "MLP"

    trials_per_worker: int = 4000
    workers: int = 4

    max_layers: int = 5
    max_neurons: int = 500
    unit_step: int = 10

    min_latent_dim: int = 1
    max_latent_dim: int = 50
    latent_step: int = 1

    seed: int = 42
    worker_timeout_seconds: float | None = None

    autoencoders: Path | None = None
    resume_studies: tuple[tuple[str, str], ...] = ()

    training: TrainingSettings = field(
        default_factory=TrainingSettings
    )
