from pathlib import Path
from runpy import run_path

import numpy as np

baseline_module = run_path(str(Path(__file__).parents[1] / "scripts/baselines/mhr_paper_baselines.py"))
build_srp_lsh_params = baseline_module["build_srp_lsh_params"]
build_superbit_params = baseline_module["build_superbit_params"]


def test_srp_lsh_is_data_independent_and_prefix_nested() -> None:
    params = build_srp_lsh_params(12, [1, 2], seed=7)
    mean_8, projection_8, rotation_8 = params[8]
    mean_16, projection_16, rotation_16 = params[16]

    assert np.count_nonzero(mean_8) == np.count_nonzero(mean_16) == 0
    assert np.array_equal(projection_8, projection_16[:, :8])
    assert np.array_equal(rotation_8, np.eye(8, dtype=np.float32))
    assert np.array_equal(rotation_16, np.eye(16, dtype=np.float32))


def test_superbit_is_orthogonal_and_prefix_nested() -> None:
    params = build_superbit_params(20, [1, 2], seed=7)
    mean_8, projection_8, rotation_8 = params[8]
    mean_16, projection_16, rotation_16 = params[16]

    assert np.count_nonzero(mean_8) == np.count_nonzero(mean_16) == 0
    assert np.array_equal(projection_8, projection_16[:, :8])
    assert np.allclose(projection_16.T @ projection_16, np.eye(16), atol=1e-5)
    assert np.array_equal(rotation_8, np.eye(8, dtype=np.float32))
    assert np.array_equal(rotation_16, np.eye(16, dtype=np.float32))
