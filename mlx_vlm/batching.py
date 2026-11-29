# Copyright © 2026 Neywa Labs Inc.

"""Array padding shared by inference and training."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pad_arrays(
    arrays: Sequence[np.ndarray],
    *,
    padding_value: int | float = 0,
    pad_to_multiple: int = 1,
    min_length: int = 1,
    max_length: int | None = None,
) -> np.ndarray:
    """Stack arrays, right-padding only the last axis without truncation.

    Leading dimensions and dtypes must match. A maximum length caps alignment
    padding, never input data. Suitable for token vectors and feature matrices.
    """
    if not arrays:
        raise ValueError("Cannot pad an empty collection.")
    if pad_to_multiple < 1 or min_length < 1:
        raise ValueError("Padding multiple and minimum length must be positive.")
    if max_length is not None and max_length < min_length:
        raise ValueError("max_length must be at least min_length.")
    first = arrays[0]
    if first.ndim < 1:
        raise ValueError("Arrays must have at least one dimension.")
    for array in arrays:
        if array.shape[:-1] != first.shape[:-1] or array.ndim != first.ndim:
            raise ValueError("Arrays must have matching non-time dimensions.")
        if array.dtype != first.dtype:
            raise ValueError("Arrays must have matching dtypes.")
    longest = max(array.shape[-1] for array in arrays)
    if max_length is not None and longest > max_length:
        raise ValueError(
            f"Input length {longest} exceeds max_length={max_length}; truncation is disabled."
        )
    length = max(
        min_length,
        ((longest + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple,
    )
    if max_length is not None:
        length = min(length, max_length)
    result = np.full(
        (len(arrays), *first.shape[:-1], length), padding_value, dtype=first.dtype
    )
    for row, array in enumerate(arrays):
        result[row, ..., : array.shape[-1]] = array
    return result
