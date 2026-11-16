"""Release transient trainer references after a training run."""

from src.modules.neuronal_networks.training.trainer import NNTrainer


def release_training_resources(trainer: NNTrainer) -> None:
    trainer.optimizer = None
    trainer.best_model_state = None
    trainer.trained_autoencoder = None

    if hasattr(trainer, "neuronal_network"):
        trainer.neuronal_network.zero_grad(set_to_none=True)
        del trainer.neuronal_network

    if hasattr(trainer, "train_data"):
        del trainer.train_data

    if hasattr(trainer, "validation_data"):
        del trainer.validation_data
