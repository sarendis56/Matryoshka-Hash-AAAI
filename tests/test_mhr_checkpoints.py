from pathlib import Path

import pytest

from mhr.checkpoints import (resolve_eval_checkpoint)


def test_default_is_model_last(tmp_path: Path) -> None:
    (tmp_path / "model_last.pt").write_bytes(b"x")
    assert resolve_eval_checkpoint(tmp_path) == tmp_path / "model_last.pt"


def test_missing_override_does_not_fall_back(tmp_path: Path) -> None:
    (tmp_path / "model_last.pt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        resolve_eval_checkpoint(tmp_path, tmp_path / "missing.pt")
