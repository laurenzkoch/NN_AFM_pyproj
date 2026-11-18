"""Save standalone training results using the existing model formats."""

import logging
from pathlib import Path

from src.config.training_settings import TrainingSettings
from src.modules.data_management.json_types import JSONValue
from src.modules.neuronal_networks.data.sources import DatasetSources
from src.modules.neuronal_networks.data.tensors import (
    TrainValidationTestDataTensors,
)
from src.modules.neuronal_networks.evaluation.export import (
    save_evaluation,
)
from src.modules.neuronal_networks.model_data_io.autoencoder_io import (
    save_autoencoders,
)
from src.modules.neuronal_networks.model_data_io.model_io import (
    save_bundle,
)
from src.modules.neuronal_networks.model_data_io.model_paths import (
    make_model_path,
)
from src.modules.neuronal_networks.models.autoencoder_collection import (
    AutoencoderCollection,
)
from src.modules.neuronal_networks.models.surrogate import (
    SurrogateModel,
)

logger = logging.getLogger(__name__)


def save_training_result(
    *,
    model: SurrogateModel | AutoencoderCollection,
    data: TrainValidationTestDataTensors,
    sources: DatasetSources,
    training: TrainingSettings,
    seed: int,
    raw_model_path: Path,
    raw_model_sha256: str,
    fixed_autoencoders: AutoencoderCollection | None,
) -> Path:
    metrics: dict[str, JSONValue] = {
        "training_csvs": [name for name in sources.training],
        "test_csvs": [name for name in sources.test],
        "raw_model_filename": raw_model_path.name,
        "raw_model_sha256": raw_model_sha256,
        "fixed_autoencoders": (fixed_autoencoders is not None),
        "training_config": {
            "learning_rate": training.learning_rate,
            "weight_decay": training.weight_decay,
            "num_epochs": training.num_epochs,
            "patience": training.patience,
            "loss_function": training.loss_function,
        },
    }

    if isinstance(model, AutoencoderCollection):
        model_path = make_model_path("AutoencoderCollections")

        save_autoencoders(
            path=model_path,
            collection=model,
            metrics=metrics,
            seed=seed,
            copy_tensors=False,
        )

    else:
        if model.pointwise:
            model_path = make_model_path("Reference_model_pointwise")
        elif fixed_autoencoders is not None:
            model_path = make_model_path("Combi_model")
        else:
            model_path = make_model_path("Reference_model")

        save_bundle(
            path=model_path,
            model=model,
            data=data,
            metrics=metrics,
            seed=seed,
            autoencoders=fixed_autoencoders,
            copy_tensors=False,
        )

    evaluation_path = save_evaluation(
        model_path=model_path,
        model=model,
        data=data,
    )

    logger.info(
        "Training model saved: %s",
        model_path,
    )
    logger.info(
        "Training evaluation saved: %s",
        evaluation_path,
    )

    return model_path
