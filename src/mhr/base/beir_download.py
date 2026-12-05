from __future__ import annotations

import fcntl
import shutil
import subprocess
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from beir import util

_BEIR_DATASET_ALIASES: dict[str, str] = {
    "touche2020": "webis-touche2020",
    "touche-2020": "webis-touche2020",
    "webis-touche-2020": "webis-touche2020",
}


def canonical_beir_dataset_name(dataset: str) -> str:
    normalized = dataset.strip()
    return _BEIR_DATASET_ALIASES.get(normalized.lower(), normalized)


def _download_zip(url: str, out_path: Path, *, backend: str) -> None:
    selected = backend.strip().lower()
    if selected not in {"auto", "python", "aria2"}:
        raise ValueError("download backend must be one of: auto, python, aria2")

    if selected in {"auto", "aria2"} and shutil.which("aria2c") is not None:
        cmd = [
            "aria2c",
            "--dir",
            str(out_path.parent),
            "--out",
            out_path.name,
            "--max-connection-per-server=16",
            "--split=16",
            "--min-split-size=1M",
            "--continue=true",
            "--allow-overwrite=true",
            url,
        ]
        subprocess.run(cmd, check=True)
        return

    if selected == "aria2":
        raise ValueError("aria2 backend requested, but `aria2c` was not found on PATH.")

    util.download_url(url, str(out_path))


def _is_complete_beir_dataset_dir(dataset_dir: Path) -> bool:
    corpus_file = dataset_dir / "corpus.jsonl"
    queries_file = dataset_dir / "queries.jsonl"
    qrels_dir = dataset_dir / "qrels"
    has_qrels = qrels_dir.is_dir() and any(qrels_dir.glob("*.tsv"))
    return corpus_file.exists() and queries_file.exists() and has_qrels


@contextmanager
def _dataset_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def resolve_beir_dataset_dir(
    dataset: str,
    data_dir: str,
    *,
    retries: int = 2,
    download_backend: str = "auto",
) -> Path:
    raw = Path(dataset)
    if raw.exists():
        return raw.resolve()

    canonical = canonical_beir_dataset_name(dataset)
    data_root = Path(data_dir)
    dataset_dir = data_root / canonical
    if _is_complete_beir_dataset_dir(dataset_dir):
        return dataset_dir.resolve()

    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / f"{canonical}.zip"
    lock_path = data_root / f".{canonical}.lock"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{canonical}.zip"

    with _dataset_lock(lock_path):
        if _is_complete_beir_dataset_dir(dataset_dir):
            return dataset_dir.resolve()

        last_error: Exception | None = None
        for _ in range(max(1, retries)):
            if _is_complete_beir_dataset_dir(dataset_dir):
                return dataset_dir.resolve()

            if zip_path.exists() and not zipfile.is_zipfile(zip_path):
                zip_path.unlink()

            if not zip_path.exists():
                tmp_zip = zip_path.with_suffix(zip_path.suffix + ".part")
                if tmp_zip.exists():
                    tmp_zip.unlink()
                _download_zip(url, tmp_zip, backend=download_backend)
                if not zipfile.is_zipfile(tmp_zip):
                    tmp_zip.unlink(missing_ok=True)
                    last_error = zipfile.BadZipFile(
                        f"Downloaded file from '{url}' is not a valid zip archive."
                    )
                    continue
                tmp_zip.replace(zip_path)

            try:
                if dataset_dir.exists() and not _is_complete_beir_dataset_dir(dataset_dir):
                    shutil.rmtree(dataset_dir, ignore_errors=True)
                with zipfile.ZipFile(zip_path, "r") as archive:
                    archive.testzip()
                    archive.extractall(path=data_root)
            except (zipfile.BadZipFile, OSError, EOFError) as exc:
                last_error = exc
                zip_path.unlink(missing_ok=True)
                shutil.rmtree(dataset_dir, ignore_errors=True)
                continue

            if _is_complete_beir_dataset_dir(dataset_dir):
                return dataset_dir.resolve()

            extracted_dirs = [p for p in data_root.iterdir() if p.is_dir() and p.name == canonical]
            if extracted_dirs:
                return extracted_dirs[0].resolve()

            last_error = FileNotFoundError(
                f"Archive '{zip_path}' extracted successfully but '{dataset_dir}' was not created."
            )

        raise ValueError(
            f"Failed to download a valid BEIR archive for dataset='{dataset}' "
            f"(canonical='{canonical}')."
        ) from last_error

    raise RuntimeError(
        f"Dataset lock released unexpectedly before the dataset became available: {dataset_dir}"
    )
