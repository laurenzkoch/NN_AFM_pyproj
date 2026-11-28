"""Machine identities and dataset split separation."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

from src.modules.data_management.hashing import canonical_hash

if TYPE_CHECKING:
    from torch import Tensor


def geometry_ids(geometry: Tensor) -> tuple[str, ...]:
    rows: Tensor = geometry.detach().cpu()

    return tuple(
        canonical_hash([float(value).hex() for value in rows[index].tolist()])
        for index in range(rows.shape[0])
    )


def require_disjoint_split_ids(ids: Mapping[str, Collection[str]]) -> None:
    overlap = set(ids["train"]).intersection(ids["test"])
    if overlap:
        raise ValueError(f"Overlapping machines: train/test, {len(overlap)}")
