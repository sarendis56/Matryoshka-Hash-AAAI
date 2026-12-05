from typing import Any, cast

import torch

from mhr.models import (ResidualCodeAdaptor, ResidualCodeAdaptorCascade)
from mhr.trainer import (MHRTrainer)


def test_residual_code_adaptor_starts_as_exact_identity() -> None:
    torch.manual_seed(7)
    adaptor = ResidualCodeAdaptor(code_bits=16, hidden_dim=8)
    logits = torch.randn(5, 16)
    assert torch.equal(adaptor(logits), logits)


def test_residual_code_adaptor_cascade_starts_as_exact_identity() -> None:
    torch.manual_seed(7)
    adaptor = ResidualCodeAdaptorCascade(code_bits=16, hidden_dim=8, depth=2)
    logits = torch.randn(5, 16)
    assert torch.equal(adaptor(logits), logits)


def test_code_adaptor_source_load_freezes_everything_else(tmp_path: Any) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self, adaptor: torch.nn.Module) -> None:
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.binary_head = torch.nn.Linear(4, 4)
            self.code_adaptor = adaptor

    source = TinyModel(torch.nn.Identity())
    checkpoint = tmp_path / "source.pt"
    torch.save({"model_state": source.state_dict(), "config": {}}, checkpoint)

    trainer = MHRTrainer.__new__(MHRTrainer)
    trainer.device = torch.device("cpu")
    trainer.model = cast(Any, TinyModel(ResidualCodeAdaptor(4, 4)))
    trainer._assert_encoding_compat = lambda _stored, _path: None  # type: ignore[assignment]
    trainer.loaded_checkpoint_path = None
    trainer.loaded_checkpoint_config = None

    trainer._load_code_adaptor_source(checkpoint)

    assert all(not p.requires_grad for p in trainer.model.encoder.parameters())
    assert all(not p.requires_grad for p in trainer.model.binary_head.parameters())
    assert all(p.requires_grad for p in trainer.model.code_adaptor.parameters())
    inputs = torch.randn(3, 4)
    source_logits = source.binary_head(source.encoder(inputs))
    loaded_logits = trainer.model.binary_head(trainer.model.encoder(inputs))
    assert torch.equal(source_logits, loaded_logits)
    assert torch.equal(trainer.model.code_adaptor(loaded_logits), loaded_logits)
