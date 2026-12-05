from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from huggingface_hub import snapshot_download, try_to_load_from_cache
from huggingface_hub.file_download import _CACHED_NO_EXIST

T = TypeVar("T")
# AttributeError is included to handle a transformers bug where checkpoint_files[0]
# is None when local_files_only=True and model weights aren't cached yet.
_LOCAL_CACHE_RECOVERABLE_EXCEPTIONS = (OSError, TypeError, ValueError, AttributeError)

_CACHE_PROBE_FILES = (
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentence_bert_config.json",
)


def resolve_hf_cache_dir(cache_dir: str | Path | None) -> str | None:
    if cache_dir is None or cache_dir == "":
        return None
    return str(Path(cache_dir).expanduser().resolve())


def should_try_local_files_first(model_name_or_path: str, cache_dir: str | None = None) -> bool:
    candidate = Path(model_name_or_path).expanduser()
    if candidate.exists():
        return True

    for filename in _CACHE_PROBE_FILES:
        cached = try_to_load_from_cache(model_name_or_path, filename, cache_dir=cache_dir)
        if isinstance(cached, str) and cached != _CACHED_NO_EXIST:
            return True
    return False


def _load_with_local_fallback(
    loader: Callable[..., T],
    model_name_or_path: str,
    *,
    cache_arg_name: str,
    cache_dir: str | None,
    local_files_only: bool,
    **kwargs: Any,
) -> T:
    load_kwargs = dict(kwargs)
    if cache_dir is not None:
        load_kwargs[cache_arg_name] = cache_dir

    try_local_first = local_files_only or should_try_local_files_first(
        model_name_or_path, cache_dir
    )
    if try_local_first:
        try:
            return loader(model_name_or_path, local_files_only=True, **load_kwargs)
        except _LOCAL_CACHE_RECOVERABLE_EXCEPTIONS:
            if local_files_only:
                raise
    return loader(model_name_or_path, local_files_only=local_files_only, **load_kwargs)


def load_transformers_component(
    loader: Callable[..., T],
    model_name_or_path: str,
    *,
    cache_dir: str | Path | None,
    local_files_only: bool = False,
    **kwargs: Any,
) -> T:
    return _load_with_local_fallback(
        loader,
        model_name_or_path,
        cache_arg_name="cache_dir",
        cache_dir=resolve_hf_cache_dir(cache_dir),
        local_files_only=local_files_only,
        **kwargs,
    )


def _find_cached_hf_snapshot(
    model_name_or_path: str, cache_dir: str | None
) -> str | None:
    """Find a complete Hub snapshot under either an HF cache root or its ``hub`` child."""
    model_path = Path(model_name_or_path).expanduser()
    if model_path.exists():
        return str(model_path)
    if cache_dir is None:
        return None

    for root in (Path(cache_dir), Path(cache_dir) / "hub"):
        config = try_to_load_from_cache(
            model_name_or_path, "config.json", cache_dir=str(root)
        )
        if not isinstance(config, str) or config == _CACHED_NO_EXIST:
            continue
        snapshot = Path(config).parent
        if not (snapshot / "config.json").is_file():
            continue
        for filename in ("model.safetensors", "pytorch_model.bin"):
            weight = try_to_load_from_cache(
                model_name_or_path, filename, cache_dir=str(root)
            )
            if (
                isinstance(weight, str)
                and weight != _CACHED_NO_EXIST
                and Path(weight).parent == snapshot
                and Path(weight).is_file()
            ):
                return str(snapshot)
    return None


def load_cross_encoder_component(
    loader: Callable[..., T],
    model_name_or_path: str,
    *,
    cache_dir: str | Path | None,
    local_files_only: bool = False,
    **kwargs: Any,
) -> T:
    """Load a CrossEncoder from an explicit local Hub snapshot."""
    resolved_cache = resolve_hf_cache_dir(cache_dir)
    load_kwargs = dict(kwargs)
    load_kwargs.pop("cache_folder", None)
    load_kwargs.pop("local_files_only", None)
    revision = load_kwargs.pop("revision", None)
    snapshot = _find_cached_hf_snapshot(model_name_or_path, resolved_cache)
    if snapshot is None:
        snapshot = snapshot_download(
            model_name_or_path,
            cache_dir=resolved_cache,
            local_files_only=local_files_only,
            revision=revision,
        )
    return loader(snapshot, **load_kwargs)
