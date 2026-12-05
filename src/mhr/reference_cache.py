"""Disk cache for MHR evaluation embedding rows.

The MHR eval design pays a second forward pass per batch to obtain
stage-2 reranking floats from the original frozen encoder. Those
embeddings are checkpoint-independent — they depend only on the encoder
name and the encoding settings — so they can be computed once per
(dataset, split, side) and reused across every intermediate eval, final
eval, and future MHR run.

Entries are ``.npz`` files holding IDs, an embedding matrix, and the
JSON-encoded key for validation. Reference floats remain fp32; shared
FEVER-family document hashes remain int8 on disk. Writes are atomic so an
interrupted run cannot leave a corrupt entry.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

FEVER_CORPUS_CACHE = "fever-climate-fever"


def shared_document_cache_dataset(dataset: str) -> str | None:
    if dataset in {"fever", "climate-fever"}:
        return FEVER_CORPUS_CACHE
    return None


def sibling_document_dataset(dataset: str) -> str | None:
    if dataset == "fever":
        return "climate-fever"
    if dataset == "climate-fever":
        return "fever"
    return None


def reference_cache_key(
    *,
    encoder_name: str,
    dataset: str,
    split: str,
    side: str,
    prefix: str,
    max_length: int,
    pooling: str,
    similarity: str,
    autocast_dtype: str,
) -> dict[str, str | int]:
    """Everything the embedding values depend on (besides the corpus text
    itself, which is identified by dataset/split)."""
    return {
        "encoder_name": encoder_name,
        "dataset": dataset,
        "split": split,
        "side": side,
        "prefix": prefix,
        "max_length": int(max_length),
        "pooling": pooling,
        "similarity": similarity,
        "autocast_dtype": autocast_dtype,
    }


def reference_cache_path(cache_dir: str | Path, key: dict[str, str | int]) -> Path:
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    slug = "".join(
        c if c.isalnum() or c in "-_" else "-" for c in f"{key['dataset']}_{key['split']}"
    )
    return Path(cache_dir) / f"{slug}_{key['side']}_{digest}.npz"


def load_embedding_rows(
    path: Path, key: dict[str, str | int]
) -> tuple[list[str], Tensor] | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            stored_key = json.loads(str(data["key"]))
            if stored_key != key:
                return None
            ids = [str(i) for i in data["ids"]]
            values = torch.from_numpy(data["floats"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[reference_cache] ignoring unreadable cache entry {path}: {exc}")
        return None
    if values.ndim != 2 or values.shape[0] != len(ids):
        return None
    return ids, values


def load_reference_floats(path: Path, key: dict[str, str | int]) -> tuple[list[str], Tensor] | None:
    """Return ``(ids, fp32 floats)`` for a valid entry, else ``None``."""
    loaded = load_embedding_rows(path, key)
    if loaded is None:
        return None
    ids, values = loaded
    return ids, values.to(torch.float32)


def save_embedding_rows(
    path: Path, key: dict[str, str | int], ids: list[str], values: Tensor
) -> None:
    """Atomically persist one cache entry (tmp file + rename).

    The tmp filename is made unique per writer (pid + random token) so that
    concurrent runs computing the *same* cache key cannot collide on a shared
    tmp path — without this, one writer's ``os.replace`` races against
    another's and raises ``FileNotFoundError`` (the shared tmp was already
    renamed away). The final ``replace`` onto ``path`` is itself atomic, so
    concurrent writers simply produce identical content and last-writer-wins.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    np.savez(
        tmp,
        key=np.array(json.dumps(key, sort_keys=True)),
        ids=np.array(ids, dtype=np.str_),
        floats=values.detach().cpu().numpy(),
    )
    # np.savez appends .npz to names lacking it.
    tmp_written = tmp if tmp.exists() else tmp.with_name(tmp.name + ".npz")
    try:
        tmp_written.replace(path)
    except FileNotFoundError:
        # A concurrent writer already renamed an identical tmp onto path and
        # our own tmp was reaped — the cache entry exists, nothing to do.
        if not path.exists():
            raise


def save_reference_floats(
    path: Path, key: dict[str, str | int], ids: list[str], floats: Tensor
) -> None:
    save_embedding_rows(path, key, ids, floats.to(torch.float32))


def rows_for_ids(cached_ids: list[str], floats: Tensor, ids: list[str]) -> Tensor | None:
    """Gather cached rows in the order of ``ids``; ``None`` if any id is
    missing (caller should fall back to recomputing)."""
    index = {cid: i for i, cid in enumerate(cached_ids)}
    try:
        order = [index[i] for i in ids]
    except KeyError:
        return None
    return floats[torch.tensor(order, dtype=torch.int64)]
