"""Filesystem-based storage utilities for uploaded images."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional
from uuid import uuid4

from . import config


@dataclass
class StoredImage:
    filename: str
    path: Path
    created_at: datetime
    size_bytes: int
    original_name: Optional[str] = None

    def to_payload(self, url: str) -> dict:
        return {
            "filename": self.filename,
            "url": url,
            "created_at": self.created_at.isoformat(),
            "size_bytes": self.size_bytes,
            "original_name": self.original_name,
        }


def _ensure_history_dir() -> Path:
    history_dir = config.HISTORY_DIR
    history_dir.mkdir(parents=True, exist_ok=True)
    return history_dir


def _sanitize_filename(name: Optional[str]) -> str:
    if not name:
        return ""
    # Strip directory components and whitespace
    return Path(name).name.strip()


def _choose_extension(original_name: Optional[str]) -> str:
    sanitized = _sanitize_filename(original_name)
    suffix = Path(sanitized).suffix.lower() if sanitized else ""
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        return suffix
    return ".png"


def save_image(
    data: bytes,
    original_name: Optional[str] = None,
    suffix: Optional[str] = None,
) -> StoredImage:
    history_dir = _ensure_history_dir()
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
    token = uuid4().hex[:8]
    if suffix:
        ext = suffix if suffix.startswith('.') else f'.{suffix}'
    else:
        ext = _choose_extension(original_name)
    filename = f"{ts}_{token}{ext}"
    path = history_dir / filename
    with open(path, "wb") as f:
        f.write(data)
    stat = path.stat()
    created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    return StoredImage(
        filename=filename,
        path=path,
        created_at=created_at,
        size_bytes=stat.st_size,
        original_name=_sanitize_filename(original_name),
    )


def _iter_images() -> Iterable[StoredImage]:
    history_dir = _ensure_history_dir()
    if not history_dir.exists():
        return []
    for entry in history_dir.iterdir():
        if not entry.is_file():
            continue
        stat = entry.stat()
        created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        yield StoredImage(
            filename=entry.name,
            path=entry,
            created_at=created_at,
            size_bytes=stat.st_size,
        )


def list_images() -> List[StoredImage]:
    images = list(_iter_images())
    images.sort(key=lambda item: item.created_at, reverse=True)
    return images


def _resolve_filename(filename: str) -> Path:
    history_dir = _ensure_history_dir()
    candidate = history_dir / filename
    try:
        candidate_resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"Image not found: {filename}")
    if history_dir.resolve() not in candidate_resolved.parents:
        raise FileNotFoundError(f"Image not found: {filename}")
    return candidate_resolved


def delete_image(filename: str) -> None:
    path = _resolve_filename(filename)
    path.unlink(missing_ok=False)


def delete_all_images() -> int:
    history_dir = _ensure_history_dir()
    count = 0
    for entry in list(history_dir.iterdir()):
        if entry.is_file():
            entry.unlink(missing_ok=True)
            count += 1
    return count


def get_image_path(filename: str) -> Path:
    return _resolve_filename(filename)
