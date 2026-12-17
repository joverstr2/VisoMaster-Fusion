"""Unit tests for portable processed-video tracking (app.helpers.processed_videos)."""

import json
from pathlib import Path

from app.helpers.processed_videos import (
    PROCESSED_VIDEOS_FILENAME,
    canonical_video_key,
    clear_processed_videos,
    get_processed_videos_path,
    is_video_processed,
    load_processed_videos,
    mark_video_processed,
    normalize_video_path,
    unmark_video_processed,
)


def test_storage_path_stays_inside_app_folder(tmp_path):
    app_root = tmp_path / "D_drive" / "VisoMaster-Fusion"
    storage_path = get_processed_videos_path(app_root)
    assert storage_path == app_root / PROCESSED_VIDEOS_FILENAME
    assert storage_path.parent == app_root
    # Must never redirect to user home or AppData
    assert Path.home() not in storage_path.parents or tmp_path.is_relative_to(Path.home())


def test_windows_path_normalization_is_case_and_slash_insensitive():
    p1 = r"D:\GIL\Vai\Clip_01.MP4"
    p2 = "d:/gil/vai/clip_01.mp4"
    assert normalize_video_path(p1) == r"D:\GIL\Vai\Clip_01.MP4"
    assert canonical_video_key(p1) == canonical_video_key(p2)


def test_mark_load_unmark_and_clear_round_trip(tmp_path):
    store = get_processed_videos_path(tmp_path)
    video_a = r"D:\GIL\Vai\Clip_A.mp4"
    video_b = str(tmp_path / "clip_b.mp4")

    assert is_video_processed(store, video_a) is False
    assert mark_video_processed(store, video_a, output_path=r"D:\WIP\out_a.mp4") is True
    assert mark_video_processed(store, video_b) is True

    # Matches with different casing and slashes
    assert is_video_processed(store, "d:/gil/vai/clip_a.mp4") is True
    assert is_video_processed(store, video_b) is True

    entries = load_processed_videos(store)
    assert len(entries) == 2
    assert entries[canonical_video_key(video_a)]["output_path"] == r"D:\WIP\out_a.mp4"

    # Unmark removes only the target entry
    assert unmark_video_processed(store, "d:/gil/vai/clip_a.mp4") is True
    assert is_video_processed(store, video_a) is False
    assert is_video_processed(store, video_b) is True

    # Clear removes everything
    assert clear_processed_videos(store) is True
    assert load_processed_videos(store) == {}


def test_corrupt_or_missing_file_returns_empty_dict(tmp_path):
    missing = tmp_path / "missing.json"
    assert load_processed_videos(missing) == {}

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert load_processed_videos(corrupt) == {}

    wrong_schema = tmp_path / "wrong.json"
    wrong_schema.write_text(json.dumps({"processed": ["bad"]}), encoding="utf-8")
    assert load_processed_videos(wrong_schema) == {}
