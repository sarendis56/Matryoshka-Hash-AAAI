from __future__ import annotations

import pytest

from mhr.rabitq import (rabitq_code_bytes)


@pytest.mark.parametrize(
    ("dimension", "expected_bytes"),
    [(64, 16), (192, 32), (448, 64), (768, 104)],
)
def test_rabitq_approximately_aligned_storage_points(
    dimension: int, expected_bytes: int
) -> None:
    assert rabitq_code_bytes(dimension) == expected_bytes


def test_rabitq_storage_rejects_nonpositive_dimension() -> None:
    with pytest.raises(ValueError, match="positive"):
        rabitq_code_bytes(0)
