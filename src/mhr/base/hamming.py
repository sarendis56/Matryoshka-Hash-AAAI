from __future__ import annotations

from typing import cast

import numpy as np


def hamming_distance_packed(q_packed: np.ndarray, d_packed: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(q_packed[:, None, :], d_packed[None, :, :])
    # Lookup-table popcount for uint8.
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return cast(np.ndarray, table[xor].sum(axis=-1))


