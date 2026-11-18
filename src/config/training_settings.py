"""Settings shared by optimization and standalone model training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

type LossFunction = Literal["mse", "relative_squared"]


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    num_epochs: int = 2000
    patience: int = 50
    loss_function: LossFunction = "mse"


@dataclass(frozen=True, slots=True)
class RawTrainingSettings:
    raw_model: Path | None = None
    training_csvs: tuple[str, ...] = ()
    seed: int = 42
    create_reports: bool = True

    training: TrainingSettings = field(default_factory=TrainingSettings)
