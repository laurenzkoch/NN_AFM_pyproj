"""Assemble single-channel predictions without collecting channel tensors."""

from collections.abc import Iterable

from torch import Tensor


def assemble_channels(
    predictions: Iterable[Tensor],
    *,
    channel_count: int,
) -> Tensor:
    if type(channel_count) is not int or channel_count < 1:
        raise ValueError("channel_count must be a positive integer.")

    output: Tensor | None = None
    filled_channels: int = 0

    for channel_index, prediction in enumerate(predictions):
        if channel_index >= channel_count:
            raise ValueError("Too many channel predictions.")

        if prediction.ndim == 0 or prediction.shape[-1] != 1:
            raise ValueError("Each prediction must contain exactly one channel.")

        if output is None:
            output = prediction.new_empty((*prediction.shape[:-1], channel_count))

        if prediction.shape[:-1] != output.shape[:-1]:
            raise ValueError("Channel prediction shapes differ.")

        if prediction.dtype != output.dtype or prediction.device != output.device:
            raise ValueError("Channel predictions must share dtype and device.")

        output[..., channel_index : channel_index + 1].copy_(prediction)
        filled_channels += 1

        del prediction

    if output is None or filled_channels != channel_count:
        raise ValueError("Missing channel predictions.")

    return output
