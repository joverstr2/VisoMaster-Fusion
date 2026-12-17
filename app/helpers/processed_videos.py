r"""
Pure (Qt-free, GPU-free) helpers for tracking target videos that have been
processed/swapped in VisoMaster Fusion.

State is persisted to ``processed_videos.json`` inside the application's
project root folder (matching ``locked_faces.json`` and ``browse_folders.json``)
so nothing is ever written to ``%APPDATA%``, user home, or ``C:`` when the app
lives on another drive.

Windows paths (``D:\GIL\clip.mp4``, ``D:/GIL/clip.mp4``, UNC shares) are
normalized with ``ntpath`` regardless of the host OS, so matching is case-
insensitive for Windows paths and identical (and testable) on every platform.
"""

from __future__ import annotations

import json
import ntpath
import os
import posixpath
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

PROCESSED_VIDEOS_FILENAME = "processed_videos.json"
PROCESSED_VIDEOS_FORMAT_VERSION = 1

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def get_processed_videos_path(project_root_path: Path | str) -> Path:
    """Return the location of ``processed_videos.json`` inside the project root."""
    return Path(project_root_path) / PROCESSED_VIDEOS_FILENAME


def _is_windows_style_path(path: str) -> bool:
    return (
        os.name == "nt"
        or bool(_WINDOWS_DRIVE_RE.match(path))
        or path.startswith("\\\\")
        or "\\" in path
    )


def normalize_video_path(path: Optional[str]) -> str:
    """Strip whitespace/quotes and normalize separators for display/storage."""
    if not path:
        return ""
    text = str(path).strip().strip('"').strip()
    if not text:
        return ""
    module = ntpath if _is_windows_style_path(text) else posixpath
    normalized = module.normpath(text)
    return "" if normalized == "." else normalized


def canonical_video_key(path: Optional[str]) -> str:
    r"""Return a canonical lookup key for a video path.

    Windows-style paths are normalized with ``ntpath`` and lowercased so
    ``D:\GIL\Clip.MP4`` and ``d:/gil/clip.mp4`` map to the same entry.
    """
    normalized = normalize_video_path(path)
    if not normalized:
        return ""
    if _is_windows_style_path(normalized):
        return normalized.lower()
    return normalized


def load_processed_videos(file_path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load the saved ``{canonical_key: metadata}`` mapping; never raises."""
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}

    raw_entries = data.get("processed") if isinstance(data, dict) else None
    if not isinstance(raw_entries, dict):
        return {}

    cleaned: Dict[str, Dict[str, Any]] = {}
    for raw_key, raw_value in raw_entries.items():
        if not isinstance(raw_key, str):
            continue
        if isinstance(raw_value, dict):
            stored_path = normalize_video_path(raw_value.get("path") or raw_key)
            key = canonical_video_key(stored_path or raw_key)
            if not key:
                continue
            entry: Dict[str, Any] = {"path": stored_path or raw_key}
            if (
                isinstance(raw_value.get("output_path"), str)
                and raw_value["output_path"].strip()
            ):
                entry["output_path"] = normalize_video_path(raw_value["output_path"])
            if (
                isinstance(raw_value.get("processed_at"), str)
                and raw_value["processed_at"].strip()
            ):
                entry["processed_at"] = raw_value["processed_at"].strip()
            cleaned[key] = entry
        elif isinstance(raw_value, str) and raw_value.strip():
            stored_path = normalize_video_path(raw_value)
            key = canonical_video_key(stored_path or raw_key)
            if key:
                cleaned[key] = {"path": stored_path or raw_key}
    return cleaned


def save_processed_videos(
    file_path: Path | str, entries: Mapping[str, Mapping[str, Any]]
) -> bool:
    """Atomically write the processed videos JSON inside the app folder."""
    payload = {
        "version": PROCESSED_VIDEOS_FORMAT_VERSION,
        "processed": {str(k): dict(v) for k, v in entries.items()},
    }
    target = Path(file_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".processed_videos_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.remove(tmp_name)
            except OSError:
                pass
            raise
    except OSError as exc:
        print(f"[WARN] Could not save processed videos file: {exc}")
        return False
    return True


def is_video_processed(
    file_path: Path | str,
    media_path: Optional[str],
    *,
    entries: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when ``media_path`` is recorded as processed."""
    key = canonical_video_key(media_path)
    if not key:
        return False
    mapping = entries if entries is not None else load_processed_videos(file_path)
    return key in mapping


def mark_video_processed(
    file_path: Path | str,
    media_path: Optional[str],
    *,
    output_path: Optional[str] = None,
    processed_at: Optional[str] = None,
) -> bool:
    """Mark ``media_path`` as processed and persist atomically."""
    normalized = normalize_video_path(media_path)
    key = canonical_video_key(normalized)
    if not key:
        return False
    entries = load_processed_videos(file_path)
    entry: Dict[str, Any] = {
        "path": normalized,
        "processed_at": processed_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    norm_output = normalize_video_path(output_path)
    if norm_output:
        entry["output_path"] = norm_output
    entries[key] = entry
    return save_processed_videos(file_path, entries)


def unmark_video_processed(file_path: Path | str, media_path: Optional[str]) -> bool:
    """Remove ``media_path`` from the processed videos list and persist."""
    key = canonical_video_key(media_path)
    if not key:
        return False
    entries = load_processed_videos(file_path)
    if key not in entries:
        return True
    entries.pop(key, None)
    return save_processed_videos(file_path, entries)


def clear_processed_videos(file_path: Path | str) -> bool:
    """Clear all recorded processed video entries."""
    return save_processed_videos(file_path, {})
