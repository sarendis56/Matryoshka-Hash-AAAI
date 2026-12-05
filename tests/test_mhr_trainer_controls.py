from typing import Any, cast

from mhr.trainer import (MHRTrainer)


def test_progressive_ranking_widths_split_epochs_evenly() -> None:
    trainer = MHRTrainer.__new__(MHRTrainer)
    trainer.cfg = cast(
        Any,
        type(
            "Config",
            (),
            {
                "stages": type("Stages", (), {"progressive_ranking_widths": [128, 64]})(),
                "optim": type("Optim", (), {"num_epochs": 8})(),
            },
        )(),
    )
    assert [trainer._ranking_width_for_epoch(epoch) for epoch in range(8)] == [
        128,
        128,
        128,
        128,
        64,
        64,
        64,
        64,
    ]
