import numpy as np
import pytest

from mhr.search.prefix_cascade import PopcountCascade, _cpu_has_vpopcntdq


@pytest.mark.skipif(not _cpu_has_vpopcntdq(), reason="requires AVX-512 VPOPCNTDQ")
@pytest.mark.parametrize("prefix_words", [1, 2])
def test_native_16_byte_cascade_matches_zero_padded_32_byte_search(prefix_words: int) -> None:
    rng = np.random.default_rng(12)
    packed = rng.integers(0, 256, size=(1039, 32), dtype=np.uint8)
    queries = rng.normal(size=(19, 256)).astype(np.float32)
    queries[:, 128:] = 0
    padded = PopcountCascade(packed, prefix_words)
    narrow = PopcountCascade(packed[:, :16], prefix_words)

    expected_scores, expected_ids = padded.search(queries, 101, 20)
    scores, ids = narrow.search(queries[:, :128], 101, 20)

    assert narrow.planes.nbytes + narrow.rest.nbytes == len(packed) * 16
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(scores, expected_scores)
