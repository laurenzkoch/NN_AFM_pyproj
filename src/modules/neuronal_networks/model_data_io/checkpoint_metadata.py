"""Read checkpoint metadata without materializing model tensor values."""

from pathlib import Path
from typing import cast

import torch


def read_checkpoint_metadata(path: Path) -> dict[str, object]:
    raw: object = torch.load(
        path,
        map_location="meta",
        weights_only=True,
    )

    if not isinstance(raw, dict) or any(not isinstance(name, str) for name in raw):
        raise TypeError("The checkpoint must contain a dictionary with string keys.")

    return cast(dict[str, object], raw)
