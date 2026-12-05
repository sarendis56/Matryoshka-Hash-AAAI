import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from mhr.config import (MHRConfig, load_config)
from mhr.jpq import (load_jpq_config)

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")) + sorted((ROOT / "configs/smoke").glob("*.yaml")))
def test_shipped_config_loads(path: Path) -> None:
    load_config(path)


@pytest.mark.parametrize("path", sorted((ROOT / "configs/jpq").glob("*.yaml")))
def test_jpq_config_loads(path: Path) -> None:
    load_jpq_config(path)


def test_unknown_key_is_rejected() -> None:
    raw = yaml.safe_load((ROOT / "configs/stage2_bge.yaml").read_text())
    raw["losses"]["lambda_typo"] = 1.0
    with pytest.raises(ValueError, match="lambda_typo"):
        MHRConfig.model_validate(raw)


def test_variants_are_valid(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    for f in (ROOT / "configs").glob("*.yaml"):
        (tmp_path / "configs" / f.name).write_text(f.read_text())
    subprocess.run([sys.executable, str(ROOT / "scripts/make_variants.py")], cwd=tmp_path, check=True)
    for f in (tmp_path / "configs/variants").glob("*.yaml"):
        load_config(f)
