"""Output channels used by neural networks, in tensor order."""

from src.config.result_channels import RESULT_CHANNELS

OUTPUT_NEURON_LIST: list[str] = [
    channel.name for channel in RESULT_CHANNELS if channel.use_for_training
]
