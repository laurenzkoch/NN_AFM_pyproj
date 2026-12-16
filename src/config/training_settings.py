"""Settings shared by optimization and standalone model training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CombiLossGrid = Literal["small_map", "full_map"]
COMBI_LOSS_GRIDS = ("small_map", "full_map")


def parse_combi_loss_grid(value: object) -> CombiLossGrid:
    if value == "small_map":
        return "small_map"
    if value == "full_map":
        return "full_map"
    raise ValueError("combi_loss_grid must be 'small_map' or 'full_map'.")


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    num_epochs: int = 2000
    patience: int = 50
    combi_loss_grid: CombiLossGrid = "small_map"


@dataclass(frozen=True, slots=True)
class RawTrainingSettings:
    raw_model: Path | None = None
    training_csvs: tuple[str, ...] = ()
    test_csvs: tuple[str, ...] = ()
    seed: int = 42
    create_reports: bool = True

    training: TrainingSettings = field(default_factory=TrainingSettings)
