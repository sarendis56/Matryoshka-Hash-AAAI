"""Shared inference acceleration helpers.

Two knobs are exposed so eval, the ablation runner, and bench-efficiency all
apply the same acceleration consistently:

- :func:`eval_autocast` returns a context manager that wraps an inference
  forward in ``torch.autocast(device_type="cuda", dtype=...)`` when
  configured. No-op on CPU, on ``fp32``, or on GPUs without bf16 support.
- :func:`maybe_compile_eval_forward` rewrites
  ``model.encode_with_binary_logits`` to its ``torch.compile``\'d form when
  ``enabled`` is True. Idempotent so callers (Trainer, bench-efficiency)
  can call it freely on the same model without paying the compile tax
  twice.

These were previously private methods on Trainer; promoted to a module so
the benchmark suite can use the same code path and the published latency
numbers reflect the realistic production inference cost.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import torch

_AUTOCAST_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
}

VALID_AUTOCAST_DTYPES: frozenset[str] = frozenset({"fp32", *_AUTOCAST_DTYPES.keys()})


@contextmanager
def eval_autocast(
    device: torch.device, dtype_name: str | None
) -> Generator[None, None, None]:
    """Context manager for inference-only autocast.

    Yields a no-op when:
      - ``dtype_name`` is None / empty / "fp32",
      - ``device`` is not CUDA,
      - dtype_name is "bf16" on a GPU that doesn't support bf16 (auto-fallback).
    """
    key = (dtype_name or "fp32").lower()
    if key == "fp32" or device.type != "cuda":
        yield
        return
    torch_dtype = _AUTOCAST_DTYPES.get(key)
    if torch_dtype is None:
        raise ValueError(
            f"Unsupported autocast dtype {key!r}. "
            f"Choose from: {', '.join(sorted(VALID_AUTOCAST_DTYPES))}."
        )
    if torch_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        yield
        return
    with torch.autocast(device_type="cuda", dtype=torch_dtype):
        yield


def maybe_compile_eval_forward(model: Any, *, enabled: bool) -> bool:
    """Idempotently compile ``model.encode_with_binary_logits`` for eval.

    Returns True when compile has been applied (now or earlier on this
    model instance), False otherwise. Uses ``dynamic=True`` so variable-
    length BEIR batches don't trigger recompilation. Marks the model with
    ``_eval_model_compiled`` so repeat calls (e.g. one per eval dataset in
    a multi-dataset eval) skip rebinding.
    """
    if not enabled:
        return getattr(model, "_eval_model_compiled", False)
    if getattr(model, "_eval_model_compiled", False):
        return True
    print("[compile] torch.compile(encode_with_binary_logits, dynamic=True) for eval")
    model.encode_with_binary_logits = torch.compile(
        model.encode_with_binary_logits, dynamic=True
    )
    model._eval_model_compiled = True
    return True


def apply_train_precision(precision: str | None, device: torch.device, *encoders: Any) -> None:
    """Training matmul precision (``optim.train_precision``); fp32 is a no-op.

    ``tf32`` enables TF32 matmuls/convs (~2.5x on A100 for a BGE-base LoRA step). The flags
    are process-wide and stay on, so in-process evals (intermediate and final) also run
    their fp32 matmuls as TF32.
    ``bf16`` wraps each encoder's forward in autocast (~3.4x) and hands back
    fp32 hidden states, so pooling, heads and losses stay fp32 (bf16 cannot hold
    +-1 hash dot products above 256 exactly). Activation checkpointing records the
    autocast state, so the backward recompute runs at the same precision.
    """
    key = (precision or "fp32").lower()
    if key == "fp32":
        return
    if key == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return
    if key not in _AUTOCAST_DTYPES:
        raise ValueError(f"Unsupported train_precision {key!r}; use fp32, tf32 or bf16.")
    for encoder in encoders:
        if encoder is None or getattr(encoder, "_train_autocast", None) == key:
            continue
        forward = encoder.forward

        def autocast_forward(*args: Any, _forward: Any = forward, **kwargs: Any) -> Any:
            with eval_autocast(device, key):
                out = _forward(*args, **kwargs)
            out.last_hidden_state = out.last_hidden_state.float()
            return out

        encoder.forward = autocast_forward
        encoder._train_autocast = key
